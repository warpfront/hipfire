// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! The ELF64 `ET_REL` adapter: extract the byte extent of one selected function
//! (a *hole*) together with the relocations and constant sections it needs, and
//! splice replacement bytes back into a copy of the object.
//!
//! The adapter only reads facts the object states: it never relocates, never
//! guesses a symbol's extent, and rejects every shape it was not written for.
//! Anchor-based selection and local call closure ([`extract_with`]) are
//! supported; the callees themselves are supplied by the caller.

use std::collections::BTreeMap;

use object::elf;
use object::read::elf::{FileHeader, Rela, SectionHeader, SectionTable, Sym, SymbolTable};
use object::{Endian, Endianness, SectionIndex, SymbolIndex};

use crate::{DataSection, Error, Fixup, RelocKind, Result, Selector, Stage};

type Header = elf::FileHeader64<Endianness>;
type Section = elf::SectionHeader64<Endianness>;

/// One selected function extent inside the object file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hole<'a> {
    symbol: String,
    section: usize,
    start: u64,
    size: u64,
    file_offset: u64,
    bytes: &'a [u8],
}

impl<'a> Hole<'a> {
    /// The selected symbol's name.
    pub fn symbol(&self) -> &str {
        &self.symbol
    }
    /// Index of the section holding the function.
    pub fn section(&self) -> usize {
        self.section
    }
    /// Section-relative start (`st_value`).
    pub fn start(&self) -> u64 {
        self.start
    }
    /// Extent length in bytes (`st_size`).
    pub fn size(&self) -> u64 {
        self.size
    }
    /// Absolute offset of the first byte in the object file.
    pub fn file_offset(&self) -> u64 {
        self.file_offset
    }
    /// The function's bytes as they appear in the file.
    pub fn bytes(&self) -> &'a [u8] {
        self.bytes
    }
}

/// The result of [`extract`]: the whole file, the holes ordered by file offset,
/// the relocations inside them and the constant sections they reference.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image<'a> {
    file: &'a [u8],
    holes: Vec<Hole<'a>>,
    fixups: Vec<Fixup>,
    data: Vec<DataSection>,
    anchor: Option<Fixup>,
}

impl<'a> Image<'a> {
    pub fn file(&self) -> &'a [u8] {
        self.file
    }
    pub fn holes(&self) -> &[Hole<'a>] {
        &self.holes
    }
    /// Relocations inside the holes, ordered by section then offset.
    pub fn fixups(&self) -> &[Fixup] {
        &self.fixups
    }
    /// Referenced constant sections, ordered by section index.
    pub fn data(&self) -> &[DataSection] {
        &self.data
    }
    /// The anchor relocation (`RelocKind::Abs64`, `section` = the anchor's
    /// section) when selected by [`Selector::Anchor`]; not a hole fixup.
    pub fn anchor(&self) -> Option<&Fixup> {
        self.anchor.as_ref()
    }

    /// A copy of the whole file with hole `i` overwritten by `replacements[i]`.
    /// There must be exactly one replacement per hole, of the hole's exact
    /// length.
    pub fn splice(&self, replacements: &[&[u8]]) -> Result<Vec<u8>> {
        if replacements.len() != self.holes.len() {
            return Err(Error::new(
                Stage::Elf,
                0,
                0,
                format!(
                    "splice: {} replacement(s) for {} hole(s)",
                    replacements.len(),
                    self.holes.len()
                ),
            ));
        }
        let mut out = self.file.to_vec();
        for (hole, rep) in self.holes.iter().zip(replacements) {
            if rep.len() as u64 != hole.size {
                return Err(Error::new(
                    Stage::Elf,
                    hole.section,
                    hole.start,
                    format!(
                        "splice: replacement for `{}` is {} bytes, hole is {}",
                        hole.symbol,
                        rep.len(),
                        hole.size
                    ),
                ));
            }
            // `extract` proved `file_offset + size <= file.len()`.
            let start = hole.file_offset as usize;
            out[start..start + rep.len()].copy_from_slice(rep);
        }
        Ok(out)
    }
}

fn elf_err(section: usize, pc: u64, reason: impl Into<String>) -> Error {
    Error::new(Stage::Elf, section, pc, reason)
}

fn read_err(e: object::read::Error) -> Error {
    elf_err(0, 0, format!("malformed ELF: {e}"))
}

fn name_of(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// Field width of an x86-64 relocation type. Unknown types are given the widest
/// width so that a field of an unknown type can never be assumed to miss a hole.
fn reloc_width(r_type: u32) -> u64 {
    match r_type {
        elf::R_X86_64_NONE => 0,
        elf::R_X86_64_8 | elf::R_X86_64_PC8 => 1,
        elf::R_X86_64_16 | elf::R_X86_64_PC16 => 2,
        elf::R_X86_64_32
        | elf::R_X86_64_32S
        | elf::R_X86_64_PC32
        | elf::R_X86_64_PLT32
        | elf::R_X86_64_GOT32
        | elf::R_X86_64_GOTPCREL
        | elf::R_X86_64_GOTPCRELX
        | elf::R_X86_64_REX_GOTPCRELX
        | elf::R_X86_64_TLSGD
        | elf::R_X86_64_TLSLD
        | elf::R_X86_64_DTPOFF32
        | elf::R_X86_64_GOTTPOFF
        | elf::R_X86_64_TPOFF32
        | elf::R_X86_64_GOTPC32
        | elf::R_X86_64_SIZE32
        | elf::R_X86_64_GOTPC32_TLSDESC => 4,
        elf::R_X86_64_TLSDESC => 16,
        _ => 8,
    }
}

fn section_flags_ok_for_data(sec: &Section, endian: Endianness) -> bool {
    let flags = sec.sh_flags(endian);
    sec.sh_type(endian) == elf::SHT_PROGBITS
        && flags & u64::from(elf::SHF_ALLOC) != 0
        && flags & u64::from(elf::SHF_EXECINSTR) == 0
        && flags & u64::from(elf::SHF_WRITE) == 0
        && flags & u64::from(elf::SHF_COMPRESSED) == 0
}

/// Parsed, validated object: header checks done, section and symbol tables read.
struct Ctx<'a> {
    file: &'a [u8],
    endian: Endianness,
    sections: SectionTable<'a, Header>,
    symbols: SymbolTable<'a, Header>,
}

type SymRec = elf::Sym64<Endianness>;

/// One relocation read from a `SHT_RELA` section.
struct Rel {
    offset: u64,
    r_type: u32,
    sym: u32,
    addend: i64,
}

impl Rel {
    fn width(&self) -> u64 {
        reloc_width(self.r_type).max(1)
    }
}

impl<'a> Ctx<'a> {
    fn parse(file: &'a [u8]) -> Result<Ctx<'a>> {
        let header = Header::parse(file).map_err(read_err)?;
        let endian = header.endian().map_err(read_err)?;
        if endian.is_big_endian() {
            return Err(elf_err(0, 0, "not a little-endian ELF"));
        }
        if header.e_type(endian) != elf::ET_REL {
            return Err(elf_err(
                0,
                0,
                format!("e_type {} is not ET_REL", header.e_type(endian)),
            ));
        }
        if header.e_machine(endian) != elf::EM_X86_64 {
            return Err(elf_err(
                0,
                0,
                format!("e_machine {} is not EM_X86_64", header.e_machine(endian)),
            ));
        }
        let sections = header.sections(endian, file).map_err(read_err)?;
        let symbols = sections
            .symbols(endian, file, elf::SHT_SYMTAB)
            .map_err(read_err)?;
        Ok(Ctx {
            file,
            endian,
            sections,
            symbols,
        })
    }

    fn sym_name(&self, sym: &SymRec) -> Result<&'a [u8]> {
        sym.name(self.endian, self.symbols.strings())
            .map_err(read_err)
    }

    /// Exactly one defined symbol of this name.
    fn find_defined(&self, name: &str) -> Result<(SymbolIndex, &'a SymRec)> {
        let mut found: Option<(SymbolIndex, &'a SymRec)> = None;
        for (index, sym) in self.symbols.enumerate() {
            if sym.st_shndx(self.endian) == elf::SHN_UNDEF {
                continue;
            }
            if self.sym_name(sym)? != name.as_bytes() {
                continue;
            }
            if found.is_some() {
                return Err(elf_err(0, 0, format!("duplicate symbol `{name}`")));
            }
            found = Some((index, sym));
        }
        found.ok_or_else(|| elf_err(0, 0, format!("no defined symbol `{name}`")))
    }

    /// An allocated, executable, non-writable `.text*` PROGBITS section.
    fn text_section(&self, index: usize) -> Result<&'a Section> {
        let endian = self.endian;
        let text = self
            .sections
            .section(SectionIndex(index))
            .map_err(read_err)?;
        let text_name = self.sections.section_name(endian, text).map_err(read_err)?;
        let flags = text.sh_flags(endian);
        if text.sh_type(endian) != elf::SHT_PROGBITS
            || flags & u64::from(elf::SHF_ALLOC) == 0
            || flags & u64::from(elf::SHF_EXECINSTR) == 0
            || flags & u64::from(elf::SHF_WRITE) != 0
            || flags & u64::from(elf::SHF_COMPRESSED) != 0
        {
            return Err(elf_err(
                index,
                0,
                "function section is not allocated, executable, non-writable PROGBITS",
            ));
        }
        if text_name != b".text" && !text_name.starts_with(b".text.") {
            return Err(elf_err(
                index,
                0,
                format!("function section `{}` is not .text*", name_of(text_name)),
            ));
        }
        Ok(text)
    }

    /// The unique nonempty defined `STT_FUNC` whose entry is `(section, value)`.
    /// With `non_interposable` the symbol must also be `STB_LOCAL` or
    /// `STV_HIDDEN`/`STV_PROTECTED`.
    fn find_entry(
        &self,
        section: usize,
        value: u64,
        non_interposable: bool,
        loc: (usize, u64),
    ) -> Result<(SymbolIndex, &'a SymRec)> {
        let endian = self.endian;
        let what = format!("section {section} offset {value:#x}");
        if section == 0 || section >= usize::from(elf::SHN_LORESERVE) {
            return Err(elf_err(
                loc.0,
                loc.1,
                format!("{what} is not a real section"),
            ));
        }
        let mut found: Option<(SymbolIndex, &'a SymRec)> = None;
        for (index, sym) in self.symbols.enumerate() {
            if sym.st_type() != elf::STT_FUNC
                || usize::from(sym.st_shndx(endian)) != section
                || sym.st_value(endian) != value
            {
                continue;
            }
            if found.is_some() {
                return Err(elf_err(
                    loc.0,
                    loc.1,
                    format!("more than one STT_FUNC at {what}"),
                ));
            }
            found = Some((index, sym));
        }
        let Some((index, sym)) = found else {
            return Err(elf_err(
                loc.0,
                loc.1,
                format!("no STT_FUNC entry at {what}"),
            ));
        };
        if sym.st_size(endian) == 0 {
            return Err(elf_err(
                loc.0,
                loc.1,
                format!("STT_FUNC at {what} has st_size 0"),
            ));
        }
        if non_interposable {
            let vis = sym.st_visibility();
            if sym.st_bind() != elf::STB_LOCAL
                && vis != elf::STV_HIDDEN
                && vis != elf::STV_PROTECTED
            {
                return Err(elf_err(
                    loc.0,
                    loc.1,
                    format!("STT_FUNC at {what} is interposable (global, default visibility)"),
                ));
            }
        }
        self.text_section(section)?;
        Ok((index, sym))
    }

    /// Every relocation of every `SHT_RELA` section applying to `target`.
    fn relocs_of(&self, target: usize) -> Result<Vec<Rel>> {
        let endian = self.endian;
        let mut out = Vec::new();
        for (rel_index, rel_sec) in self.sections.enumerate() {
            let applies = rel_sec.sh_info(endian) as usize == target;
            match rel_sec.sh_type(endian) {
                elf::SHT_REL if applies => {
                    return Err(elf_err(
                        rel_index.0,
                        0,
                        "SHT_REL relocations against the function section are not supported",
                    ));
                }
                elf::SHT_RELA if applies => {}
                _ => continue,
            }
            let Some((relas, link)) = rel_sec.rela(endian, self.file).map_err(read_err)? else {
                continue;
            };
            if link != self.symbols.section() {
                return Err(elf_err(
                    rel_index.0,
                    0,
                    "relocation section is not linked to the symbol table",
                ));
            }
            for rela in relas {
                out.push(Rel {
                    offset: rela.r_offset(endian),
                    r_type: rela.r_type(endian, false),
                    sym: rela.r_sym(endian, false),
                    addend: rela.r_addend(endian),
                });
            }
        }
        Ok(out)
    }

    /// The relocation symbol `sym_idx` as `(defining section, value, label)`,
    /// which must be defined in a real section.
    fn defined_target(
        &self,
        sym_idx: u32,
        loc: (usize, u64),
    ) -> Result<(usize, u64, String, &'a Section)> {
        let endian = self.endian;
        let target_sym = self
            .symbols
            .symbol(SymbolIndex(sym_idx as usize))
            .map_err(read_err)?;
        let t_shndx = target_sym.st_shndx(endian);
        if sym_idx == 0 || t_shndx == elf::SHN_UNDEF || t_shndx >= elf::SHN_LORESERVE {
            return Err(elf_err(
                loc.0,
                loc.1,
                "relocation target symbol is not defined in a local section",
            ));
        }
        let t_index = usize::from(t_shndx);
        let t_sec = self
            .sections
            .section(SectionIndex(t_index))
            .map_err(read_err)?;
        let t_name = self
            .sections
            .section_name(endian, t_sec)
            .map_err(read_err)?;
        let t_value = target_sym.st_value(endian);
        if t_value > t_sec.sh_size(endian) {
            return Err(elf_err(
                loc.0,
                loc.1,
                "relocation target value is past its section",
            ));
        }
        let label = if target_sym.st_type() == elf::STT_SECTION {
            name_of(t_name)
        } else {
            name_of(self.sym_name(target_sym)?)
        };
        Ok((t_index, t_value, label, t_sec))
    }

    /// Validate symbol `sym` as a function extent and read its bytes.
    fn build_hole(&self, sym_index: SymbolIndex, sym: &SymRec) -> Result<Hole<'a>> {
        let endian = self.endian;
        let name = name_of(self.sym_name(sym)?);
        if sym.st_type() != elf::STT_FUNC {
            return Err(elf_err(0, 0, format!("symbol `{name}` is not STT_FUNC")));
        }
        let size = sym.st_size(endian);
        if size == 0 {
            return Err(elf_err(0, 0, format!("symbol `{name}` has st_size 0")));
        }
        let shndx = sym.st_shndx(endian);
        if shndx == elf::SHN_UNDEF || shndx >= elf::SHN_LORESERVE {
            return Err(elf_err(
                0,
                0,
                format!("symbol `{name}` has special section index {shndx:#x}"),
            ));
        }
        let text_index = usize::from(shndx);
        let text = self.text_section(text_index)?;

        let start = sym.st_value(endian);
        let end = start
            .checked_add(size)
            .ok_or_else(|| elf_err(text_index, start, "extent end overflows"))?;
        let sec_size = text.sh_size(endian);
        if end > sec_size {
            return Err(elf_err(
                text_index,
                start,
                format!("extent {start:#x}..{end:#x} is past section size {sec_size:#x}"),
            ));
        }
        let sec_off = text.sh_offset(endian);
        let file_offset = sec_off
            .checked_add(start)
            .ok_or_else(|| elf_err(text_index, start, "file offset overflows"))?;
        let file_end = file_offset
            .checked_add(size)
            .ok_or_else(|| elf_err(text_index, start, "file extent end overflows"))?;
        if file_end > self.file.len() as u64 {
            return Err(elf_err(
                text_index,
                start,
                format!(
                    "extent file range {file_offset:#x}..{file_end:#x} is past the {:#x}-byte file",
                    self.file.len()
                ),
            ));
        }
        let sec_data = text.data(endian, self.file).map_err(read_err)?;
        if sec_data.len() as u64 != sec_size {
            return Err(elf_err(
                text_index,
                0,
                "section data length differs from sh_size",
            ));
        }
        let bytes = &sec_data[start as usize..end as usize];

        // No other function may alias the extent.
        for (index, other) in self.symbols.enumerate() {
            if index == sym_index
                || other.st_type() != elf::STT_FUNC
                || usize::from(other.st_shndx(endian)) != text_index
            {
                continue;
            }
            let o_start = other.st_value(endian);
            let o_size = other.st_size(endian);
            let o_end = o_start.saturating_add(o_size);
            let overlaps = if o_size == 0 {
                o_start >= start && o_start < end
            } else {
                o_start < end && o_end > start
            };
            if overlaps {
                return Err(elf_err(
                    text_index,
                    o_start,
                    format!(
                        "function `{}` overlaps the extent of `{name}`",
                        name_of(self.sym_name(other)?)
                    ),
                ));
            }
        }
        Ok(Hole {
            symbol: name,
            section: text_index,
            start,
            size,
            file_offset,
            bytes,
        })
    }

    /// Relocations whose field touches `hole`'s extent.
    fn hole_fixups(
        &self,
        hole: &Hole<'a>,
        fixups: &mut Vec<Fixup>,
        targets: &mut BTreeMap<usize, DataSection>,
    ) -> Result<()> {
        let endian = self.endian;
        let text_index = hole.section;
        let (start, end) = (hole.start, hole.start + hole.size);
        for rel in self.relocs_of(text_index)? {
            let offset = rel.offset;
            let r_type = rel.r_type;
            let field_end = offset
                .checked_add(rel.width())
                .ok_or_else(|| elf_err(text_index, offset, "relocation field end overflows"))?;
            if !(offset < end && field_end > start) {
                continue;
            }
            if offset < start || field_end > end {
                return Err(elf_err(
                    text_index,
                    offset,
                    format!("relocation type {r_type} straddles the extent boundary"),
                ));
            }
            if r_type != elf::R_X86_64_PC32 && r_type != elf::R_X86_64_PLT32 {
                return Err(elf_err(
                    text_index,
                    offset,
                    format!(
                        "relocation type {r_type} inside the extent is not R_X86_64_PC32 \
                         or R_X86_64_PLT32"
                    ),
                ));
            }
            let (t_index, t_value, label, t_sec) =
                self.defined_target(rel.sym, (text_index, offset))?;
            let t_exec = t_sec.sh_flags(endian) & u64::from(elf::SHF_EXECINSTR) != 0;
            let kind = if t_exec {
                // A call: `S + A + 4` (the field ends the instruction) must be
                // the entry of a local function.
                let entry = i128::from(t_value) + i128::from(rel.addend) + 4;
                let entry = u64::try_from(entry).map_err(|_| {
                    elf_err(text_index, offset, "call target is outside its section")
                })?;
                self.find_entry(t_index, entry, true, (text_index, offset))?;
                if r_type == elf::R_X86_64_PLT32 {
                    RelocKind::Plt32
                } else {
                    RelocKind::Pc32
                }
            } else {
                if r_type == elf::R_X86_64_PLT32 {
                    return Err(elf_err(
                        text_index,
                        offset,
                        "R_X86_64_PLT32 does not target a local function entry",
                    ));
                }
                if !section_flags_ok_for_data(t_sec, endian) {
                    return Err(elf_err(
                        text_index,
                        offset,
                        format!(
                            "relocation target section `{}` is not allocated, non-executable, \
                             non-writable PROGBITS",
                            name_of(
                                self.sections
                                    .section_name(endian, t_sec)
                                    .map_err(read_err)?
                            )
                        ),
                    ));
                }
                if let std::collections::btree_map::Entry::Vacant(slot) = targets.entry(t_index) {
                    let bytes = t_sec.data(endian, self.file).map_err(read_err)?;
                    slot.insert(DataSection::new(
                        t_index,
                        name_of(
                            self.sections
                                .section_name(endian, t_sec)
                                .map_err(read_err)?,
                        ),
                        t_sec.sh_addralign(endian),
                        bytes.to_vec(),
                    ));
                }
                RelocKind::Pc32
            };
            fixups.push(Fixup::new(
                text_index,
                offset,
                kind,
                label,
                Some((t_index, t_value)),
                rel.addend,
            ));
        }
        Ok(())
    }

    /// Resolve the anchor `name`: its relocation and the function it points at.
    fn anchor(&self, name: &str) -> Result<(SymbolIndex, &'a SymRec, Fixup)> {
        let endian = self.endian;
        let (_, a_sym) = self.find_defined(name)?;
        if a_sym.st_type() != elf::STT_OBJECT {
            return Err(elf_err(0, 0, format!("anchor `{name}` is not STT_OBJECT")));
        }
        if a_sym.st_size(endian) != 8 {
            return Err(elf_err(
                0,
                0,
                format!(
                    "anchor `{name}` has st_size {}, not 8",
                    a_sym.st_size(endian)
                ),
            ));
        }
        let shndx = a_sym.st_shndx(endian);
        if shndx >= elf::SHN_LORESERVE {
            return Err(elf_err(
                0,
                0,
                format!("anchor `{name}` has special section index {shndx:#x}"),
            ));
        }
        let a_index = usize::from(shndx);
        let a_sec = self
            .sections
            .section(SectionIndex(a_index))
            .map_err(read_err)?;
        let flags = a_sec.sh_flags(endian);
        if a_sec.sh_type(endian) != elf::SHT_PROGBITS
            || flags & u64::from(elf::SHF_ALLOC) == 0
            || flags & u64::from(elf::SHF_EXECINSTR) != 0
            || flags & u64::from(elf::SHF_COMPRESSED) != 0
        {
            return Err(elf_err(
                a_index,
                0,
                "anchor section is not allocated, non-executable PROGBITS",
            ));
        }
        let value = a_sym.st_value(endian);
        let field_end = value
            .checked_add(8)
            .filter(|&e| e <= a_sec.sh_size(endian))
            .ok_or_else(|| elf_err(a_index, value, "anchor field is past its section"))?;
        let mut hits = self
            .relocs_of(a_index)?
            .into_iter()
            .filter(|r| r.offset < field_end && r.offset.saturating_add(r.width()) > value);
        let Some(rel) = hits.next() else {
            return Err(elf_err(a_index, value, "anchor has no relocation"));
        };
        if hits.next().is_some() {
            return Err(elf_err(
                a_index,
                value,
                "anchor field has more than one relocation",
            ));
        }
        if rel.r_type != elf::R_X86_64_64 || rel.offset != value {
            return Err(elf_err(
                a_index,
                rel.offset,
                "anchor relocation is not an R_X86_64_64 covering exactly its 8-byte field",
            ));
        }
        let (t_index, t_value, label, _) = self.defined_target(rel.sym, (a_index, value))?;
        let entry = i128::from(t_value) + i128::from(rel.addend);
        let entry = u64::try_from(entry)
            .map_err(|_| elf_err(a_index, value, "anchor target is outside its section"))?;
        let (f_index, f_sym) = self.find_entry(t_index, entry, false, (a_index, value))?;
        Ok((
            f_index,
            f_sym,
            Fixup::new(
                a_index,
                value,
                RelocKind::Abs64,
                label,
                Some((t_index, t_value)),
                rel.addend,
            ),
        ))
    }
}

/// Select a function and gather its holes, fixups and constant sections.
pub fn extract<'a>(file: &'a [u8], sel: Selector<'_>) -> Result<Image<'a>> {
    extract_with(file, sel, &[])
}

/// [`extract`] plus one extra hole per `(section, entry st_value)` in
/// `callees`, each naming a unique, nonempty, defined, non-interposable
/// `STT_FUNC` in `.text*`. Inside the holes `R_X86_64_PLT32`/`R_X86_64_PC32`
/// are also admitted as call fixups when they target such a function entry.
pub fn extract_with<'a>(
    file: &'a [u8],
    sel: Selector<'_>,
    callees: &[(usize, u64)],
) -> Result<Image<'a>> {
    let ctx = Ctx::parse(file)?;

    let (primary_index, primary_sym, anchor) = match sel {
        Selector::Symbol(name) => {
            let (i, s) = ctx.find_defined(name)?;
            (i, s, None)
        }
        Selector::Anchor(name) => {
            let (i, s, fx) = ctx.anchor(name)?;
            (i, s, Some(fx))
        }
    };
    let primary = ctx.build_hole(primary_index, primary_sym)?;

    let mut seen = std::collections::BTreeSet::new();
    seen.insert((primary.section, primary.start));
    let mut holes = vec![primary];
    for &(section, value) in callees {
        if !seen.insert((section, value)) {
            return Err(elf_err(
                section,
                value,
                "callee entry is duplicated or is the selected function",
            ));
        }
        let (index, sym) = ctx.find_entry(section, value, true, (section, value))?;
        holes.push(ctx.build_hole(index, sym)?);
    }
    holes.sort_by_key(|h| h.file_offset);

    let mut fixups: Vec<Fixup> = Vec::new();
    let mut targets: BTreeMap<usize, DataSection> = BTreeMap::new();
    for hole in &holes {
        ctx.hole_fixups(hole, &mut fixups, &mut targets)?;
    }
    fixups.sort_by_key(|f| (f.section(), f.offset()));
    for pair in fixups.windows(2) {
        if pair[1].section() == pair[0].section()
            && pair[1].offset() < pair[0].offset() + u64::from(pair[0].kind().width())
        {
            return Err(elf_err(
                pair[1].section(),
                pair[1].offset(),
                "relocation fields overlap",
            ));
        }
    }

    Ok(Image {
        file,
        holes,
        fixups,
        data: targets.into_values().collect(),
        anchor,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use object::write::{Object, Relocation, Symbol, SymbolSection};
    use object::{
        Architecture, BinaryFormat, RelocationFlags, SectionKind, SymbolFlags, SymbolKind,
        SymbolScope,
    };

    const QT53: &[u8] = include_bytes!("../tests/fixtures/qt53.o");
    const FN: &str = "_RNvNtCs7pmmUuFTLJr_14pm_cpu_fixture7x86_51224mq4g128v2_row_dot_cached";

    fn kind_of(err: &Error) -> Stage {
        err.stage
    }

    fn func_sym(name: &str, section: object::write::SectionId, value: u64, size: u64) -> Symbol {
        Symbol {
            name: name.as_bytes().to_vec(),
            value,
            size,
            kind: SymbolKind::Text,
            scope: SymbolScope::Linkage,
            weak: false,
            section: SymbolSection::Section(section),
            flags: SymbolFlags::None,
        }
    }

    fn pc32(offset: u64, symbol: object::write::SymbolId, addend: i64) -> Relocation {
        reloc(offset, symbol, addend, elf::R_X86_64_PC32)
    }

    fn reloc(offset: u64, symbol: object::write::SymbolId, addend: i64, r_type: u32) -> Relocation {
        Relocation {
            offset,
            symbol,
            addend,
            flags: RelocationFlags::Elf { r_type },
        }
    }

    fn new_obj() -> Object<'static> {
        Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little)
    }

    /// A 64-byte `.text.f` with `f` at 16..48, plus a 16-byte `.rodata` and a
    /// defined, constant-pool symbol `k` in it. Returns the object and handles.
    struct Base {
        obj: Object<'static>,
        text: object::write::SectionId,
        rodata: object::write::SectionId,
        k: object::write::SymbolId,
    }

    fn base() -> Base {
        let mut obj = new_obj();
        let text = obj.add_section(vec![], b".text.f".to_vec(), SectionKind::Text);
        obj.append_section_data(text, &[0x90; 64], 16);
        let rodata = obj.add_section(vec![], b".rodata".to_vec(), SectionKind::ReadOnlyData);
        obj.append_section_data(rodata, &[7; 16], 16);
        let k = obj.add_symbol(Symbol {
            name: b"k".to_vec(),
            value: 8,
            size: 0,
            kind: SymbolKind::Label,
            scope: SymbolScope::Compilation,
            weak: false,
            section: SymbolSection::Section(rodata),
            flags: SymbolFlags::None,
        });
        Base {
            obj,
            text,
            rodata,
            k,
        }
    }

    fn write(b: Base) -> Vec<u8> {
        b.obj.write().expect("object writes")
    }

    #[test]
    fn fixture_hole_fixups_and_data() {
        let img = extract(QT53, Selector::Symbol(FN)).expect("extract");
        assert_eq!(img.file(), QT53);
        assert_eq!(img.holes().len(), 1);
        let h = &img.holes()[0];
        assert_eq!(h.symbol(), FN);
        assert_eq!(h.section(), 5);
        assert_eq!(h.start(), 0);
        assert_eq!(h.size(), 1037);
        assert_eq!(h.file_offset(), 144);
        assert_eq!(h.bytes(), &QT53[144..144 + 1037]);

        let got: Vec<_> = img
            .fixups()
            .iter()
            .map(|f| (f.section(), f.offset(), f.kind(), f.symbol(), f.addend()))
            .collect();
        assert_eq!(
            got,
            vec![
                (5, 47, RelocKind::Pc32, ".rodata", -4),
                (5, 57, RelocKind::Pc32, ".LCPI0_1", -4),
                (5, 691, RelocKind::Pc32, ".rodata", -4),
                (5, 712, RelocKind::Pc32, ".LCPI0_1", -4),
            ]
        );
        assert_eq!(img.fixups()[0].target(), Some((3, 0)));
        assert_eq!(img.fixups()[1].target(), Some((4, 0)));

        let data: Vec<_> = img
            .data()
            .iter()
            .map(|d| (d.section(), d.name(), d.align(), d.bytes().len()))
            .collect();
        assert_eq!(
            data,
            vec![(3, ".rodata", 64, 64), (4, ".rodata.cst4", 4, 4)]
        );
        assert_eq!(img.data()[0].bytes(), &QT53[0x40..0x80]);
        assert_eq!(img.data()[1].bytes(), &QT53[0x80..0x84]);
    }

    #[test]
    fn splice_identity_and_change() {
        let img = extract(QT53, Selector::Symbol(FN)).expect("extract");
        let same = img.splice(&[img.holes()[0].bytes()]).expect("splice");
        assert_eq!(same, QT53);

        let mut changed = img.holes()[0].bytes().to_vec();
        changed[100] ^= 0xff;
        let out = img.splice(&[&changed]).expect("splice");
        assert_eq!(out.len(), QT53.len());
        let diff: Vec<usize> = (0..out.len()).filter(|&i| out[i] != QT53[i]).collect();
        assert_eq!(diff, vec![144 + 100]);
    }

    #[test]
    fn splice_rejects_bad_counts_and_lengths() {
        let img = extract(QT53, Selector::Symbol(FN)).expect("extract");
        let ok = img.holes()[0].bytes();
        let e = img.splice(&[]).unwrap_err();
        assert_eq!(kind_of(&e), Stage::Elf);
        let e = img.splice(&[ok, ok]).unwrap_err();
        assert_eq!(kind_of(&e), Stage::Elf);
        let e = img.splice(&[&ok[1..]]).unwrap_err();
        assert_eq!(kind_of(&e), Stage::Elf);
        let longer = [ok, &[0u8]].concat();
        let e = img.splice(&[&longer]).unwrap_err();
        assert_eq!(kind_of(&e), Stage::Elf);
    }

    #[test]
    fn fixture_anchor_matches_symbol_selector() {
        let by_sym = extract(QT53, Selector::Symbol(FN)).expect("symbol");
        let by_anchor = extract(QT53, Selector::Anchor("PM_CPU_QT53")).expect("anchor");
        assert_eq!(by_anchor.holes(), by_sym.holes());
        assert_eq!(by_anchor.fixups(), by_sym.fixups());
        assert_eq!(by_anchor.data(), by_sym.data());
        assert_eq!(by_sym.anchor(), None);
        let a = by_anchor.anchor().expect("anchor fixup");
        assert_eq!(*a, Fixup::new(7, 0, RelocKind::Abs64, FN, Some((5, 0)), 0));
        assert_eq!(
            by_anchor.splice(&[by_anchor.holes()[0].bytes()]).unwrap(),
            QT53
        );
    }

    #[test]
    fn fixture_anchor_missing_is_rejected() {
        let e = extract(QT53, Selector::Anchor("PM_CPU_NOPE")).unwrap_err();
        assert_eq!(kind_of(&e), Stage::Elf);
        // A function is not an anchor.
        let e = extract(QT53, Selector::Anchor(FN)).unwrap_err();
        assert_eq!(kind_of(&e), Stage::Elf);
        assert!(e.reason.contains("STT_OBJECT"), "{e}");
    }

    #[test]
    fn wrong_machine_and_type_rejected() {
        let mut bad = QT53.to_vec();
        bad[18..20].copy_from_slice(&elf::EM_AARCH64.to_le_bytes());
        let e = extract(&bad, Selector::Symbol(FN)).unwrap_err();
        assert_eq!(kind_of(&e), Stage::Elf);
        assert!(e.reason.contains("EM_X86_64"), "{e}");

        let mut bad = QT53.to_vec();
        bad[16..18].copy_from_slice(&elf::ET_EXEC.to_le_bytes());
        let e = extract(&bad, Selector::Symbol(FN)).unwrap_err();
        assert_eq!(kind_of(&e), Stage::Elf);
        assert!(e.reason.contains("ET_REL"), "{e}");

        // Wrong object machine written by the object writer.
        let obj = Object::new(BinaryFormat::Elf, Architecture::Aarch64, Endianness::Little);
        let bytes = obj.write().expect("write");
        let e = extract(&bytes, Selector::Symbol("f")).unwrap_err();
        assert_eq!(kind_of(&e), Stage::Elf);
    }

    #[test]
    fn truncated_files_rejected() {
        for n in [0, 10, 63, 64, 143, 144 + 500, QT53.len() - 1] {
            let e = extract(&QT53[..n], Selector::Symbol(FN)).unwrap_err();
            assert_eq!(kind_of(&e), Stage::Elf, "len {n}: {e}");
        }
    }

    #[test]
    fn missing_symbol_rejected() {
        let e = extract(QT53, Selector::Symbol("nope")).unwrap_err();
        assert_eq!(kind_of(&e), Stage::Elf);
        assert!(e.reason.contains("no defined symbol"), "{e}");
    }

    #[test]
    fn happy_synthetic_object() {
        let mut b = base();
        let f = b.obj.add_symbol(func_sym("f", b.text, 16, 32));
        let _ = f;
        let rosym = b.obj.section_symbol(b.rodata);
        b.obj.add_relocation(b.text, pc32(20, rosym, -4)).unwrap();
        b.obj.add_relocation(b.text, pc32(30, b.k, -4)).unwrap();
        // Outside the extent: ignored, even if it would be rejected inside.
        b.obj
            .add_relocation(b.text, reloc(0, b.k, 0, elf::R_X86_64_GOTPCREL))
            .unwrap();
        let bytes = write(b);
        let img = extract(&bytes, Selector::Symbol("f")).expect("extract");
        let h = &img.holes()[0];
        assert_eq!((h.start(), h.size()), (16, 32));
        assert_eq!(h.bytes(), &[0x90; 32]);
        let got: Vec<_> = img
            .fixups()
            .iter()
            .map(|f| (f.offset(), f.symbol().to_string(), f.addend()))
            .collect();
        assert_eq!(
            got,
            vec![(20, ".rodata".to_string(), -4), (30, "k".to_string(), -4)]
        );
        assert_eq!(img.fixups()[1].target().map(|t| t.1), Some(8));
        assert_eq!(img.data().len(), 1);
        assert_eq!(img.data()[0].name(), ".rodata");
        assert_eq!(img.data()[0].bytes(), &[7; 16]);
    }

    #[test]
    fn duplicate_symbol_rejected() {
        let mut b = base();
        b.obj.add_symbol(func_sym("f", b.text, 0, 16));
        b.obj.add_symbol(func_sym("f", b.text, 32, 16));
        let e = extract(&write(b), Selector::Symbol("f")).unwrap_err();
        assert_eq!(kind_of(&e), Stage::Elf);
        assert!(e.reason.contains("duplicate"), "{e}");
    }

    #[test]
    fn data_symbol_rejected() {
        let mut b = base();
        let mut s = func_sym("f", b.text, 16, 32);
        s.kind = SymbolKind::Data;
        b.obj.add_symbol(s);
        let e = extract(&write(b), Selector::Symbol("f")).unwrap_err();
        assert_eq!(kind_of(&e), Stage::Elf);
        assert!(e.reason.contains("STT_FUNC"), "{e}");
    }

    #[test]
    fn zero_size_symbol_rejected() {
        let mut b = base();
        b.obj.add_symbol(func_sym("f", b.text, 16, 0));
        let e = extract(&write(b), Selector::Symbol("f")).unwrap_err();
        assert_eq!(kind_of(&e), Stage::Elf);
    }

    #[test]
    fn extent_past_section_end_rejected() {
        let mut b = base();
        b.obj.add_symbol(func_sym("f", b.text, 48, 32));
        let e = extract(&write(b), Selector::Symbol("f")).unwrap_err();
        assert_eq!(kind_of(&e), Stage::Elf);
        assert!(e.reason.contains("past section size"), "{e}");

        let mut b = base();
        b.obj.add_symbol(func_sym("f", b.text, u64::MAX - 4, 32));
        let e = extract(&write(b), Selector::Symbol("f")).unwrap_err();
        assert_eq!(kind_of(&e), Stage::Elf);
    }

    #[test]
    fn non_text_section_rejected() {
        let mut b = base();
        // A function symbol placed in `.rodata` (not executable, not .text*).
        b.obj.add_symbol(func_sym("f", b.rodata, 0, 8));
        let e = extract(&write(b), Selector::Symbol("f")).unwrap_err();
        assert_eq!(kind_of(&e), Stage::Elf);

        let mut obj = new_obj();
        let sec = obj.add_section(vec![], b".init_stub".to_vec(), SectionKind::Text);
        obj.append_section_data(sec, &[0x90; 16], 16);
        obj.add_symbol(func_sym("f", sec, 0, 16));
        let e = extract(&obj.write().unwrap(), Selector::Symbol("f")).unwrap_err();
        assert_eq!(kind_of(&e), Stage::Elf);
        assert!(e.reason.contains(".text*"), "{e}");
    }

    #[test]
    fn overlapping_second_func_rejected() {
        for (o_start, o_size) in [(8, 16), (40, 16), (24, 4), (0, 64), (16, 32), (16, 0)] {
            let mut b = base();
            b.obj.add_symbol(func_sym("f", b.text, 16, 32));
            b.obj.add_symbol(func_sym("g", b.text, o_start, o_size));
            let e = extract(&write(b), Selector::Symbol("f")).unwrap_err();
            assert_eq!(kind_of(&e), Stage::Elf, "{o_start}+{o_size}: {e}");
            assert!(e.reason.contains("overlaps"), "{e}");
        }
        // Adjacent functions are fine.
        let mut b = base();
        b.obj.add_symbol(func_sym("f", b.text, 16, 32));
        b.obj.add_symbol(func_sym("g", b.text, 0, 16));
        b.obj.add_symbol(func_sym("h", b.text, 48, 16));
        extract(&write(b), Selector::Symbol("f")).expect("adjacent functions do not alias");
    }

    #[test]
    fn straddling_relocation_rejected() {
        // Over the end: field 46..50 against extent 16..48.
        let mut b = base();
        b.obj.add_symbol(func_sym("f", b.text, 16, 32));
        b.obj.add_relocation(b.text, pc32(46, b.k, -4)).unwrap();
        let e = extract(&write(b), Selector::Symbol("f")).unwrap_err();
        assert_eq!(kind_of(&e), Stage::Elf);
        assert!(e.reason.contains("straddles"), "{e}");

        // Over the start: field 14..18.
        let mut b = base();
        b.obj.add_symbol(func_sym("f", b.text, 16, 32));
        b.obj.add_relocation(b.text, pc32(14, b.k, -4)).unwrap();
        let e = extract(&write(b), Selector::Symbol("f")).unwrap_err();
        assert!(e.reason.contains("straddles"), "{e}");

        // An 8-byte field touching the end from inside.
        let mut b = base();
        b.obj.add_symbol(func_sym("f", b.text, 16, 32));
        b.obj
            .add_relocation(b.text, reloc(44, b.k, 0, elf::R_X86_64_64))
            .unwrap();
        let e = extract(&write(b), Selector::Symbol("f")).unwrap_err();
        assert!(e.reason.contains("straddles"), "{e}");
    }

    #[test]
    fn gotpcrel_inside_extent_rejected() {
        let mut b = base();
        b.obj.add_symbol(func_sym("f", b.text, 16, 32));
        b.obj
            .add_relocation(b.text, reloc(20, b.k, -4, elf::R_X86_64_GOTPCREL))
            .unwrap();
        let e = extract(&write(b), Selector::Symbol("f")).unwrap_err();
        assert_eq!(kind_of(&e), Stage::Elf);
        assert!(e.reason.contains("not R_X86_64_PC32"), "{e}");
    }

    #[test]
    fn plt32_to_data_symbol_rejected() {
        let mut b = base();
        b.obj.add_symbol(func_sym("f", b.text, 16, 32));
        b.obj
            .add_relocation(b.text, reloc(20, b.k, -4, elf::R_X86_64_PLT32))
            .unwrap();
        let e = extract(&write(b), Selector::Symbol("f")).unwrap_err();
        assert_eq!(kind_of(&e), Stage::Elf);
        assert!(e.reason.contains("PLT32"), "{e}");
    }

    #[test]
    fn plt32_to_undefined_rejected() {
        let mut b = base();
        b.obj.add_symbol(func_sym("f", b.text, 16, 32));
        let ext = b.obj.add_symbol(Symbol {
            name: b"external".to_vec(),
            value: 0,
            size: 0,
            kind: SymbolKind::Text,
            scope: SymbolScope::Dynamic,
            weak: false,
            section: SymbolSection::Undefined,
            flags: SymbolFlags::None,
        });
        b.obj
            .add_relocation(b.text, reloc(20, ext, -4, elf::R_X86_64_PLT32))
            .unwrap();
        let e = extract(&write(b), Selector::Symbol("f")).unwrap_err();
        assert_eq!(kind_of(&e), Stage::Elf);
        assert!(e.reason.contains("not defined"), "{e}");
    }

    fn local_func(name: &str, section: object::write::SectionId, v: u64, size: u64) -> Symbol {
        let mut s = func_sym(name, section, v, size);
        s.scope = SymbolScope::Compilation;
        s
    }

    /// Global, `STV_DEFAULT` (the writer gives `Linkage` scope hidden visibility).
    fn default_func(name: &str, section: object::write::SectionId, v: u64, size: u64) -> Symbol {
        let mut s = func_sym(name, section, v, size);
        s.scope = SymbolScope::Dynamic;
        s
    }

    fn hidden_func(name: &str, section: object::write::SectionId, v: u64, size: u64) -> Symbol {
        let mut s = func_sym(name, section, v, size);
        s.flags = SymbolFlags::Elf {
            st_info: (elf::STB_GLOBAL << 4) | elf::STT_FUNC,
            st_other: elf::STV_HIDDEN,
        };
        s
    }

    fn call_fixup_case(r_type: u32, via_section_symbol: bool) -> Vec<u8> {
        let mut b = base();
        b.obj.add_symbol(func_sym("f", b.text, 16, 32));
        let g = b.obj.add_symbol(local_func("g", b.text, 0, 16));
        let target = if via_section_symbol {
            b.obj.section_symbol(b.text)
        } else {
            g
        };
        b.obj
            .add_relocation(b.text, reloc(20, target, -4, r_type))
            .unwrap();
        write(b)
    }

    #[test]
    fn call_fixups_to_local_entries_admitted() {
        for (r_type, kind) in [
            (elf::R_X86_64_PLT32, RelocKind::Plt32),
            (elf::R_X86_64_PC32, RelocKind::Pc32),
        ] {
            for via_section in [false, true] {
                let bytes = call_fixup_case(r_type, via_section);
                let img = extract(&bytes, Selector::Symbol("f")).expect("extract");
                assert_eq!(img.fixups().len(), 1);
                let fx = &img.fixups()[0];
                assert_eq!((fx.offset(), fx.kind(), fx.addend()), (20, kind, -4));
                let sec = img.holes()[0].section();
                assert_eq!(fx.target(), Some((sec, 0)));
                assert_eq!(fx.symbol(), if via_section { ".text.f" } else { "g" });
                assert!(img.data().is_empty());
            }
        }
    }

    #[test]
    fn call_fixup_to_mid_function_or_interposable_rejected() {
        // Mid-function: section symbol with an addend that lands inside g.
        let mut b = base();
        b.obj.add_symbol(func_sym("f", b.text, 16, 32));
        b.obj.add_symbol(local_func("g", b.text, 0, 16));
        let ts = b.obj.section_symbol(b.text);
        b.obj
            .add_relocation(b.text, reloc(20, ts, 0, elf::R_X86_64_PLT32))
            .unwrap();
        let e = extract(&write(b), Selector::Symbol("f")).unwrap_err();
        assert_eq!(kind_of(&e), Stage::Elf);

        // Default-visibility global callee.
        let mut b = base();
        b.obj.add_symbol(func_sym("f", b.text, 16, 32));
        let g = b.obj.add_symbol(default_func("g", b.text, 0, 16));
        b.obj
            .add_relocation(b.text, reloc(20, g, -4, elf::R_X86_64_PLT32))
            .unwrap();
        let e = extract(&write(b), Selector::Symbol("f")).unwrap_err();
        assert_eq!(kind_of(&e), Stage::Elf);
        assert!(e.reason.contains("interposable"), "{e}");

        // Hidden global callee is fine.
        let mut b = base();
        b.obj.add_symbol(func_sym("f", b.text, 16, 32));
        let g = b.obj.add_symbol(hidden_func("g", b.text, 0, 16));
        b.obj
            .add_relocation(b.text, reloc(20, g, -4, elf::R_X86_64_PLT32))
            .unwrap();
        extract(&write(b), Selector::Symbol("f")).expect("hidden callee");
    }

    fn callee_base() -> Base {
        let mut b = base();
        b.obj.add_symbol(func_sym("f", b.text, 16, 32));
        b.obj.add_symbol(local_func("g", b.text, 0, 16));
        b.obj.add_symbol(hidden_func("h", b.text, 48, 16));
        b
    }

    #[test]
    fn extract_with_adds_callee_holes_in_file_order() {
        let bytes = write(callee_base());
        let sec = extract(&bytes, Selector::Symbol("f")).unwrap().holes()[0].section();
        let img = extract_with(&bytes, Selector::Symbol("f"), &[(sec, 48), (sec, 0)]).unwrap();
        let got: Vec<_> = img
            .holes()
            .iter()
            .map(|h| (h.symbol().to_string(), h.start(), h.size()))
            .collect();
        assert_eq!(
            got,
            vec![
                ("g".to_string(), 0, 16),
                ("f".to_string(), 16, 32),
                ("h".to_string(), 48, 16)
            ]
        );
        let reps: Vec<&[u8]> = img.holes().iter().map(Hole::bytes).collect();
        assert_eq!(img.splice(&reps).unwrap(), bytes);
    }

    #[test]
    fn extract_with_rejects_bad_callees() {
        // Interposable global, undefined, duplicates, not a FUNC entry.
        let mut b = callee_base();
        b.obj.add_symbol(func_sym("i", b.text, 0, 0)); // zero-size twin of g's entry
        let bytes = write(b);
        let sec = extract(&bytes, Selector::Symbol("f")).unwrap().holes()[0].section();
        let sym = Selector::Symbol("f");
        for callees in [
            vec![(sec, 16)],
            vec![(sec, 0), (sec, 0)],
            vec![(sec, 4)],
            vec![(sec, 1000)],
            vec![(0, 0)],
            vec![(sec + 100, 0)],
        ] {
            let e = extract_with(&bytes, sym, &callees).unwrap_err();
            assert_eq!(kind_of(&e), Stage::Elf, "{callees:?}: {e}");
        }

        let bytes = write(callee_base());
        let sec = extract(&bytes, Selector::Symbol("f")).unwrap().holes()[0].section();
        let e = extract_with(&bytes, sym, &[(sec, 0), (sec, 0)]).unwrap_err();
        assert!(e.reason.contains("duplicated"), "{e}");
        let e = extract_with(&bytes, sym, &[(sec, 16)]).unwrap_err();
        assert!(e.reason.contains("duplicated"), "{e}");
        let e = extract_with(&bytes, sym, &[(sec, 4)]).unwrap_err();
        assert!(e.reason.contains("no STT_FUNC"), "{e}");
        // The rodata section is not text.
        let e = extract_with(&bytes, sym, &[(sec + 1, 0)]).unwrap_err();
        assert_eq!(kind_of(&e), Stage::Elf);

        // Default-visibility global callee is interposable.
        let mut b = base();
        b.obj.add_symbol(func_sym("f", b.text, 16, 32));
        b.obj.add_symbol(default_func("g", b.text, 0, 16));
        let bytes = write(b);
        let e = extract_with(&bytes, sym, &[(sec, 0)]).unwrap_err();
        assert_eq!(kind_of(&e), Stage::Elf);
        assert!(e.reason.contains("interposable"), "{e}");

        // An undefined symbol cannot be named by (section, offset); a data
        // symbol at the entry is not a FUNC.
        let mut b = base();
        b.obj.add_symbol(func_sym("f", b.text, 16, 32));
        let mut d = local_func("d", b.text, 0, 16);
        d.kind = SymbolKind::Data;
        b.obj.add_symbol(d);
        let bytes = write(b);
        let e = extract_with(&bytes, sym, &[(sec, 0)]).unwrap_err();
        assert!(e.reason.contains("no STT_FUNC"), "{e}");
    }

    #[test]
    fn extract_with_callee_fixups_are_gathered() {
        let mut b = callee_base();
        let rosym = b.obj.section_symbol(b.rodata);
        b.obj.add_relocation(b.text, pc32(4, rosym, -4)).unwrap();
        let ts = b.obj.section_symbol(b.text);
        b.obj
            .add_relocation(b.text, reloc(20, ts, 44, elf::R_X86_64_PLT32))
            .unwrap();
        let bytes = write(b);
        let sec = extract(&bytes, Selector::Symbol("g")).unwrap().holes()[0].section();
        let img = extract_with(&bytes, Selector::Symbol("f"), &[(sec, 0)]).unwrap();
        let got: Vec<_> = img
            .fixups()
            .iter()
            .map(|f| (f.offset(), f.kind()))
            .collect();
        assert_eq!(got, vec![(4, RelocKind::Pc32), (20, RelocKind::Plt32)]);
    }

    /// `f` at 16..48 in `.text.f`, anchor `A` (8 bytes) at 0 of a writable
    /// relro section; each reloc is `(field offset, r_type, addend)` against
    /// the text section symbol.
    fn anchored(
        f_kind: SymbolKind,
        a_kind: SymbolKind,
        a_size: u64,
        rels: &[(u64, u32, i64)],
    ) -> Vec<u8> {
        let mut b = base();
        let mut f = func_sym("f", b.text, 16, 32);
        f.kind = f_kind;
        b.obj.add_symbol(f);
        b.obj.add_symbol(local_func("g", b.text, 0, 16));
        let data = b.obj.add_section(
            vec![],
            b".data.rel.ro.A".to_vec(),
            SectionKind::ReadOnlyDataWithRel,
        );
        b.obj.append_section_data(data, &[0; 16], 8);
        let mut a = func_sym("A", data, 0, a_size);
        a.kind = a_kind;
        b.obj.add_symbol(a);
        let ts = b.obj.section_symbol(b.text);
        for &(off, r_type, addend) in rels {
            b.obj
                .add_relocation(data, reloc(off, ts, addend, r_type))
                .unwrap();
        }
        write(b)
    }

    const R64: u32 = elf::R_X86_64_64;

    #[test]
    fn anchor_via_section_symbol_and_addend() {
        let bytes = anchored(SymbolKind::Text, SymbolKind::Data, 8, &[(0, R64, 16)]);
        let img = extract(&bytes, Selector::Anchor("A")).expect("anchor");
        let h = &img.holes()[0];
        assert_eq!((h.symbol(), h.start(), h.size()), ("f", 16, 32));
        let a = img.anchor().expect("anchor fixup");
        assert_eq!(
            (a.offset(), a.kind(), a.addend()),
            (0, RelocKind::Abs64, 16)
        );
        assert_eq!(a.symbol(), ".text.f");
        assert_eq!(a.target(), Some((h.section(), 0)));
        assert_ne!(a.section(), h.section());
        assert!(img.fixups().is_empty());
        // Same hole through the symbol selector.
        let by_sym = extract(&bytes, Selector::Symbol("f")).unwrap();
        assert_eq!(by_sym.holes(), img.holes());
    }

    #[test]
    fn anchor_rejections() {
        let reject = |bytes: Vec<u8>, name: &str, why: &str| {
            let e = extract(&bytes, Selector::Anchor(name)).unwrap_err();
            assert_eq!(kind_of(&e), Stage::Elf, "{why}: {e}");
        };
        let ok = [(0, R64, 16)];
        reject(
            anchored(SymbolKind::Text, SymbolKind::Data, 8, &ok),
            "B",
            "missing",
        );
        reject(
            anchored(SymbolKind::Text, SymbolKind::Data, 4, &ok),
            "A",
            "size 4",
        );
        reject(
            anchored(SymbolKind::Text, SymbolKind::Data, 16, &ok),
            "A",
            "size 16",
        );
        reject(
            anchored(SymbolKind::Text, SymbolKind::Text, 8, &ok),
            "A",
            "FUNC anchor",
        );
        reject(
            anchored(SymbolKind::Text, SymbolKind::Data, 8, &[]),
            "A",
            "no reloc",
        );
        reject(
            anchored(
                SymbolKind::Text,
                SymbolKind::Data,
                8,
                &[(0, R64, 16), (4, R64, 16)],
            ),
            "A",
            "two relocs",
        );
        reject(
            anchored(
                SymbolKind::Text,
                SymbolKind::Data,
                8,
                &[(0, elf::R_X86_64_PC32, 16)],
            ),
            "A",
            "PC32",
        );
        reject(
            anchored(SymbolKind::Text, SymbolKind::Data, 8, &[(4, R64, 16)]),
            "A",
            "misaligned field",
        );
        // Mid-function addend, a non-entry offset, negative.
        for addend in [20, 8, 48, -16] {
            reject(
                anchored(SymbolKind::Text, SymbolKind::Data, 8, &[(0, R64, addend)]),
                "A",
                "bad addend",
            );
        }
        // Target entry exists but is not a FUNC.
        reject(
            anchored(SymbolKind::Data, SymbolKind::Data, 8, &ok),
            "A",
            "not a FUNC",
        );
    }

    #[test]
    fn anchor_duplicate_and_undefined_target_rejected() {
        let mut b = base();
        b.obj.add_symbol(func_sym("f", b.text, 16, 32));
        let data = b.obj.add_section(
            vec![],
            b".data.rel.ro.A".to_vec(),
            SectionKind::ReadOnlyDataWithRel,
        );
        b.obj.append_section_data(data, &[0; 16], 8);
        for off in [0, 8] {
            let mut a = func_sym("A", data, off, 8);
            a.kind = SymbolKind::Data;
            b.obj.add_symbol(a);
        }
        let ts = b.obj.section_symbol(b.text);
        b.obj.add_relocation(data, reloc(0, ts, 16, R64)).unwrap();
        let e = extract(&write(b), Selector::Anchor("A")).unwrap_err();
        assert_eq!(kind_of(&e), Stage::Elf);
        assert!(e.reason.contains("duplicate"), "{e}");

        // Relocation against an undefined symbol.
        let mut b = base();
        b.obj.add_symbol(func_sym("f", b.text, 16, 32));
        let data = b.obj.add_section(
            vec![],
            b".data.rel.ro.A".to_vec(),
            SectionKind::ReadOnlyDataWithRel,
        );
        b.obj.append_section_data(data, &[0; 8], 8);
        let mut a = func_sym("A", data, 0, 8);
        a.kind = SymbolKind::Data;
        b.obj.add_symbol(a);
        let ext = b.obj.add_symbol(Symbol {
            name: b"external".to_vec(),
            value: 0,
            size: 0,
            kind: SymbolKind::Text,
            scope: SymbolScope::Dynamic,
            weak: false,
            section: SymbolSection::Undefined,
            flags: SymbolFlags::None,
        });
        b.obj.add_relocation(data, reloc(0, ext, 0, R64)).unwrap();
        let e = extract(&write(b), Selector::Anchor("A")).unwrap_err();
        assert_eq!(kind_of(&e), Stage::Elf);
    }

    #[test]
    fn undefined_target_rejected() {
        let mut b = base();
        b.obj.add_symbol(func_sym("f", b.text, 16, 32));
        let ext = b.obj.add_symbol(Symbol {
            name: b"external".to_vec(),
            value: 0,
            size: 0,
            kind: SymbolKind::Label,
            scope: SymbolScope::Dynamic,
            weak: false,
            section: SymbolSection::Undefined,
            flags: SymbolFlags::None,
        });
        b.obj.add_relocation(b.text, pc32(20, ext, -4)).unwrap();
        let e = extract(&write(b), Selector::Symbol("f")).unwrap_err();
        assert_eq!(kind_of(&e), Stage::Elf);
        assert!(e.reason.contains("not defined"), "{e}");
    }

    #[test]
    fn bad_target_sections_rejected() {
        // Writable target.
        let mut b = base();
        b.obj.add_symbol(func_sym("f", b.text, 16, 32));
        let data = b
            .obj
            .add_section(vec![], b".data".to_vec(), SectionKind::Data);
        b.obj.append_section_data(data, &[1; 8], 8);
        let ds = b.obj.section_symbol(data);
        b.obj.add_relocation(b.text, pc32(20, ds, -4)).unwrap();
        let e = extract(&write(b), Selector::Symbol("f")).unwrap_err();
        assert_eq!(kind_of(&e), Stage::Elf);
        assert!(e.reason.contains("non-writable"), "{e}");

        // NOBITS target.
        let mut b = base();
        b.obj.add_symbol(func_sym("f", b.text, 16, 32));
        let bss = b
            .obj
            .add_section(vec![], b".bss".to_vec(), SectionKind::UninitializedData);
        b.obj.append_section_bss(bss, 8, 8);
        let bs = b.obj.section_symbol(bss);
        b.obj.add_relocation(b.text, pc32(20, bs, -4)).unwrap();
        let e = extract(&write(b), Selector::Symbol("f")).unwrap_err();
        assert_eq!(kind_of(&e), Stage::Elf);

        // Executable target (the function's own section).
        let mut b = base();
        b.obj.add_symbol(func_sym("f", b.text, 16, 32));
        let ts = b.obj.section_symbol(b.text);
        b.obj.add_relocation(b.text, pc32(20, ts, -4)).unwrap();
        let e = extract(&write(b), Selector::Symbol("f")).unwrap_err();
        assert_eq!(kind_of(&e), Stage::Elf);
    }

    #[test]
    fn overlapping_fixups_rejected() {
        let mut b = base();
        b.obj.add_symbol(func_sym("f", b.text, 16, 32));
        b.obj.add_relocation(b.text, pc32(20, b.k, -4)).unwrap();
        b.obj.add_relocation(b.text, pc32(22, b.k, -4)).unwrap();
        let e = extract(&write(b), Selector::Symbol("f")).unwrap_err();
        assert_eq!(kind_of(&e), Stage::Elf);
        assert!(e.reason.contains("overlap"), "{e}");
    }
}
