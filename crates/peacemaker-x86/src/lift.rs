// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Checked lift of a function (and its local call closure) out of an ELF64
//! `ET_REL` object (design §4 "Two different object proofs", R6, R8).
//!
//! [`checked`] decodes every byte of each selected extent, attaches every
//! relocation to exactly one permitted field (the disp32 of a RIP-relative
//! operand, or the rel32 of a `call`), builds the control-flow graph of each
//! extent, follows every direct local `call rel32` to its callee until the
//! closure is complete, and proves that re-encoding reproduces the input
//! object byte for byte. It proves identity only: it makes no termination or
//! semantic claim, and a straight-line A-form function lifts to exactly the
//! `Fallthrough…Return` stream the A track expects.
//!
//! The functions of the result are in the order of [`elf::Image::holes`]
//! (ascending file offset), not call order; a call edge's `to` is the callee's
//! entry in the callee's own section.

use std::collections::{BTreeMap, BTreeSet};

use sha2::{Digest, Sha256};

use crate::elf::{Hole, Image};
use crate::{
    decode, elf, encode, table, Base, Edge, EdgeKind, Error, Fixup, FormId, Function, Inst, Lifted,
    LiftedInst, Operand, RelocKind, Result, Selector, Stage,
};

/// A function entry: `(section index, section-relative start)`.
type Entry = (usize, u64);

fn sha256(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

fn has_rip(inst: &Inst) -> bool {
    inst.args()
        .iter()
        .any(|a| matches!(a, Some(Operand::Mem(m)) if m.base() == Base::Rip))
}

/// How an instruction leaves the straight line.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Flow {
    /// Falls through to the next instruction.
    Next,
    /// Conditional branch: target and fallthrough.
    Cond,
    /// Unconditional branch: target only.
    Jump,
    /// Direct call: callee entry and fallthrough.
    Call,
    /// Return.
    Ret,
}

fn flow(id: FormId) -> Flow {
    match id {
        FormId::JbRel32 | FormId::JaeRel32 => Flow::Cond,
        FormId::JmpRel8 => Flow::Jump,
        FormId::CallRel32 => Flow::Call,
        FormId::Ret => Flow::Ret,
        _ => Flow::Next,
    }
}

/// `next_pc + rel` of a relative-branch instruction, by checked signed
/// arithmetic; `None` when the form has no displacement or the result leaves
/// `0..=u64::MAX`.
fn rel_target(inst: &Inst, next_pc: u64) -> Option<u64> {
    let Some(Operand::Rel(rel)) = inst.args()[0] else {
        return None;
    };
    i64::try_from(next_pc)
        .ok()?
        .checked_add(i64::from(rel))
        .and_then(|t| u64::try_from(t).ok())
}

/// The fixups whose field overlaps `pc..next_pc` of `section`, in order.
/// `fixups` is ordered by `(section, offset)` with no overlapping fields; a
/// violation only makes a relocation look unattached, which `checked` rejects.
fn touching(
    fixups: &[Fixup],
    section: usize,
    pc: u64,
    next_pc: u64,
) -> impl Iterator<Item = (usize, &Fixup)> {
    let lo = fixups.partition_point(|f| {
        let end = f.offset().saturating_add(u64::from(f.kind().width()));
        (f.section(), end) <= (section, pc)
    });
    fixups[lo..]
        .iter()
        .enumerate()
        .map(move |(i, f)| (lo + i, f))
        .take_while(move |(_, f)| f.section() == section && f.offset() < next_pc)
}

/// One extent after decoding, fixup attachment and per-instruction identity.
struct Extent {
    insts: Vec<LiftedInst>,
    /// The re-encoded extent, byte for byte the same as the input.
    encoded: Vec<u8>,
    /// `(instruction index, callee entry)` for every `call rel32`, in order.
    calls: Vec<(usize, Entry)>,
}

/// Attaches the fixup (if any) of one decoded instruction and resolves its
/// call target. Permitted fields: the disp32 of a RIP-relative operand
/// (`PC32` to a constant section) and the rel32 of a `call` (`PC32`/`PLT32`,
/// zero prelink displacement). A `call` without a fixup uses its encoded
/// displacement and must stay in the section.
fn attach(
    image: &Image<'_>,
    inst: &Inst,
    section: usize,
    pc: u64,
    next_pc: u64,
) -> Result<(Option<usize>, Option<Entry>)> {
    let err = |stage: Stage, why: String| Err(Error::new(stage, section, pc, why));
    let id = inst.id();
    let imm = u64::from(table::row(id).imm().bytes());
    let mut found = touching(image.fixups(), section, pc, next_pc);
    let first = found.next();
    if found.next().is_some() {
        return err(
            Stage::Elf,
            "more than one fixup inside one instruction".into(),
        );
    }
    let call = id == FormId::CallRel32;
    match (has_rip(inst), call, first) {
        (true, _, None) => err(Stage::Elf, "RIP-relative operand has no fixup".into()),
        (true, _, Some((x, f))) => {
            let field = next_pc - imm - 4;
            if f.kind() != RelocKind::Pc32 || f.offset() != field {
                return err(
                    Stage::Elf,
                    format!(
                        "fixup ({:?} at {:#x}) is not the PC32 disp32 field at {field:#x}",
                        f.kind(),
                        f.offset()
                    ),
                );
            }
            let to_data = f
                .target()
                .is_some_and(|(s, _)| image.data().iter().any(|d| d.section() == s));
            if !to_data {
                return err(
                    Stage::Elf,
                    format!(
                        "RIP-relative fixup against `{}` does not target a constant section",
                        f.symbol()
                    ),
                );
            }
            Ok((Some(x), None))
        }
        (false, true, Some((x, f))) => {
            let field = next_pc - imm;
            if !matches!(f.kind(), RelocKind::Pc32 | RelocKind::Plt32) || f.offset() != field {
                return err(
                    Stage::Elf,
                    format!(
                        "fixup ({:?} at {:#x}) is not the PC32/PLT32 rel32 field at {field:#x}",
                        f.kind(),
                        f.offset()
                    ),
                );
            }
            if inst.args()[0] != Some(Operand::Rel(0)) {
                return err(
                    Stage::Elf,
                    "relocated call has a non-zero prelink displacement".into(),
                );
            }
            let Some((t_section, t_value)) = f.target() else {
                return err(
                    Stage::Elf,
                    format!("call to undefined symbol `{}`", f.symbol()),
                );
            };
            if image.data().iter().any(|d| d.section() == t_section) {
                return err(
                    Stage::Cfg,
                    format!(
                        "call fixup against `{}` targets a constant section",
                        f.symbol()
                    ),
                );
            }
            // `S + A + (next_pc - P)`.
            let target =
                i128::from(t_value) + i128::from(f.addend()) + i128::from(next_pc - f.offset());
            let Ok(target) = u64::try_from(target) else {
                return err(
                    Stage::Cfg,
                    format!("call target {target} is outside its section"),
                );
            };
            Ok((Some(x), Some((t_section, target))))
        }
        (false, true, None) => {
            let Some(target) = rel_target(inst, next_pc) else {
                return err(Stage::Cfg, "call displacement leaves the section".into());
            };
            Ok((None, Some((section, target))))
        }
        (false, false, Some((_, f))) => err(
            Stage::Elf,
            format!(
                "fixup at {:#x} inside an instruction without a relocatable field",
                f.offset()
            ),
        ),
        (false, false, None) => Ok((None, None)),
    }
}

/// Decodes every byte of `hole`, attaches fixups and proves each instruction
/// re-encodes to its input bytes. Marks the attached fixups in `used`.
fn lift_extent(image: &Image<'_>, hole: &Hole<'_>, used: &mut [bool]) -> Result<Extent> {
    let section = hole.section();
    let bytes = hole.bytes();
    let mut insts: Vec<LiftedInst> = Vec::new();
    let mut encoded = Vec::with_capacity(bytes.len());
    let mut calls = Vec::new();
    let mut off = 0usize;
    while off < bytes.len() {
        let pc = hole.start() + off as u64;
        let (inst, len) =
            decode::one(&bytes[off..]).map_err(|e| Error::new(e.stage, section, pc, e.reason))?;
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
        let (fixup, callee) = attach(image, &inst, section, pc, next_pc)?;
        if let Some(x) = fixup {
            used[x] = true;
        }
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
        encoded.extend_from_slice(enc.as_bytes());
        if let Some(target) = callee {
            calls.push((insts.len(), target));
        }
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
    Ok(Extent {
        insts,
        encoded,
        calls,
    })
}

/// Where a call target lies relative to the extents selected so far.
enum Located {
    Entry,
    Interior,
    Outside,
}

fn locate(holes: &[Hole<'_>], (section, pc): Entry) -> Located {
    for h in holes.iter().filter(|h| h.section() == section) {
        if pc == h.start() {
            return Located::Entry;
        }
        if pc > h.start() && pc - h.start() < h.size() {
            return Located::Interior;
        }
    }
    Located::Outside
}

/// The call targets that are not yet extents. A target inside an extent but
/// not at its start is an interior entry and fails.
fn unresolved_callees(image: &Image<'_>, extents: &[Extent]) -> Result<Vec<Entry>> {
    let mut missing = BTreeSet::new();
    for (hole, ext) in image.holes().iter().zip(extents) {
        for &(i, target) in &ext.calls {
            match locate(image.holes(), target) {
                Located::Entry => {}
                Located::Interior => {
                    return Err(Error::new(
                        Stage::Cfg,
                        hole.section(),
                        ext.insts[i].pc(),
                        format!(
                            "call into the interior of a function (section {} offset {:#x})",
                            target.0, target.1
                        ),
                    ))
                }
                Located::Outside => {
                    missing.insert(target);
                }
            }
        }
    }
    Ok(missing.into_iter().collect())
}

/// Builds the edges of one extent and proves its shape: every branch target is
/// an instruction start inside the extent, nothing falls off the end, every
/// instruction is reachable from the entry and a `ret` exists.
fn cfg(fi: usize, hole: &Hole<'_>, ext: &Extent, edges: &mut Vec<Edge>) -> Result<()> {
    let section = hole.section();
    let insts = &ext.insts;
    let end = hole.start() + hole.size();
    let bad = |pc: u64, why: String| Err(Error::new(Stage::Cfg, section, pc, why));
    // Successor instruction indices (branch target, fallthrough).
    let mut succ: Vec<[Option<usize>; 2]> = Vec::with_capacity(insts.len());
    for (i, li) in insts.iter().enumerate() {
        let (pc, next_pc) = (li.pc(), li.next_pc());
        let id = li.inst().id();
        let kind = flow(id);
        let mut s = [None, None];
        if matches!(kind, Flow::Cond | Flow::Jump) {
            let Some(target) = rel_target(li.inst(), next_pc) else {
                return bad(pc, format!("{id:?} displacement leaves the address space"));
            };
            if !(hole.start()..end).contains(&target) {
                return bad(
                    pc,
                    format!(
                        "{id:?} target {target:#x} is outside the extent {:#x}..{end:#x}",
                        hole.start()
                    ),
                );
            }
            let Ok(ti) = insts.binary_search_by_key(&target, LiftedInst::pc) else {
                return bad(
                    pc,
                    format!("{id:?} target {target:#x} is not an instruction start"),
                );
            };
            edges.push(Edge::new(fi, pc, Some(target), EdgeKind::Branch));
            s[0] = Some(ti);
        }
        if kind == Flow::Call {
            let Ok(c) = ext.calls.binary_search_by_key(&i, |c| c.0) else {
                return bad(pc, "call without a resolved callee".into());
            };
            edges.push(Edge::new(fi, pc, Some(ext.calls[c].1 .1), EdgeKind::Call));
        }
        if kind == Flow::Ret {
            edges.push(Edge::new(fi, pc, None, EdgeKind::Return));
        }
        if matches!(kind, Flow::Next | Flow::Cond | Flow::Call) {
            if i + 1 == insts.len() {
                return bad(
                    pc,
                    format!("extent falls off its end after {id:?} (does not end in ret or jmp)"),
                );
            }
            edges.push(Edge::new(fi, pc, Some(next_pc), EdgeKind::Fallthrough));
            s[1] = Some(i + 1);
        }
        succ.push(s);
    }

    let mut seen = vec![false; insts.len()];
    let mut stack = vec![0usize];
    seen[0] = true;
    while let Some(i) = stack.pop() {
        for &n in succ[i].iter().flatten() {
            if !seen[n] {
                seen[n] = true;
                stack.push(n);
            }
        }
    }
    if let Some(i) = seen.iter().position(|s| !s) {
        return bad(
            insts[i].pc(),
            "instruction is not reachable from the entry (data island or dead code)".into(),
        );
    }
    if !insts.iter().any(|i| i.inst().id() == FormId::Ret) {
        return bad(hole.start(), "no reachable ret in the extent".into());
    }
    Ok(())
}

/// Rejects any call cycle. `sites[f]` lists `(callee function, call pc)`.
fn acyclic(holes: &[Hole<'_>], sites: &[Vec<(usize, u64)>]) -> Result<()> {
    // 0 unvisited, 1 on the DFS stack, 2 finished.
    let mut state = vec![0u8; sites.len()];
    for root in 0..sites.len() {
        if state[root] != 0 {
            continue;
        }
        state[root] = 1;
        let mut stack = vec![(root, 0usize)];
        while let Some((f, next)) = stack.last_mut() {
            let f = *f;
            let Some(&(callee, pc)) = sites[f].get(*next) else {
                state[f] = 2;
                stack.pop();
                continue;
            };
            *next += 1;
            match state[callee] {
                1 => {
                    return Err(Error::new(
                        Stage::Cfg,
                        holes[f].section(),
                        pc,
                        format!(
                            "recursion: `{}` calls `{}` which is already being lifted",
                            holes[f].symbol(),
                            holes[callee].symbol()
                        ),
                    ))
                }
                0 => {
                    state[callee] = 1;
                    stack.push((callee, 0));
                }
                _ => {}
            }
        }
    }
    Ok(())
}

/// Lifts the function named by `sel` (and every local function it calls) and
/// proves the lift against the input.
///
/// Per extent: decode every byte; attach each relocation to its one permitted
/// field; re-encode every instruction to its input bytes; build the CFG.
/// Calls extend the selection through [`elf::extract_with`] until no call
/// leaves it (each callee once). Then: no call cycle; splice all fresh
/// re-encodings into the input and require the whole result equals it. The
/// anchor relocation of a [`Selector::Anchor`] lift is appended to the result's
/// fixups after the hole fixups.
pub fn checked(file: &[u8], sel: Selector<'_>) -> Result<Lifted> {
    let mut callees: Vec<Entry> = Vec::new();
    let (image, extents) = loop {
        let image = elf::extract_with(file, sel, &callees)?;
        let fixups = image.fixups();
        let mut used = vec![false; fixups.len()];
        let extents = image
            .holes()
            .iter()
            .map(|h| lift_extent(&image, h, &mut used))
            .collect::<Result<Vec<_>>>()?;
        if let Some(x) = used.iter().position(|u| !u) {
            let f = &fixups[x];
            return Err(Error::new(
                Stage::Elf,
                f.section(),
                f.offset(),
                "fixup does not belong to any instruction",
            ));
        }
        let missing = unresolved_callees(&image, &extents)?;
        if missing.is_empty() {
            break (image, extents);
        }
        callees.extend(missing);
    };

    let holes = image.holes();
    let index: BTreeMap<Entry, usize> = holes
        .iter()
        .enumerate()
        .map(|(i, h)| ((h.section(), h.start()), i))
        .collect();
    let mut functions = Vec::with_capacity(holes.len());
    let mut edges = Vec::new();
    let mut sites: Vec<Vec<(usize, u64)>> = Vec::with_capacity(holes.len());
    let mut encoded: Vec<Vec<u8>> = Vec::with_capacity(holes.len());
    for (fi, (hole, ext)) in holes.iter().zip(extents).enumerate() {
        cfg(fi, hole, &ext, &mut edges)?;
        let mut calls = Vec::with_capacity(ext.calls.len());
        for &(i, target) in &ext.calls {
            let pc = ext.insts[i].pc();
            let Some(&callee) = index.get(&target) else {
                return Err(Error::new(
                    Stage::Cfg,
                    hole.section(),
                    pc,
                    "call target is not a selected function entry",
                ));
            };
            calls.push((callee, pc));
        }
        sites.push(calls);
        let Extent {
            insts, encoded: re, ..
        } = ext;
        functions.push(Function::new(
            hole.symbol(),
            hole.section(),
            hole.start(),
            hole.size(),
            insts,
            sha256(hole.bytes()),
        )?);
        encoded.push(re);
    }
    acyclic(holes, &sites)?;

    let reps: Vec<&[u8]> = encoded.iter().map(Vec::as_slice).collect();
    let spliced = image.splice(&reps)?;
    if spliced != file {
        let at = spliced
            .iter()
            .zip(file)
            .position(|(a, b)| a != b)
            .unwrap_or(spliced.len().min(file.len()));
        let hole = holes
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

    let mut fixups = image.fixups().to_vec();
    fixups.extend(image.anchor().cloned());
    Lifted::new(
        functions,
        edges,
        fixups,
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
    use std::collections::HashMap;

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
    fn ret_before_the_end_is_an_unreachable_tail() {
        // The second `ret` follows a `ret` and nothing branches to it.
        let mut code = ret();
        code.extend(ret());
        fails(&object(&code, None, &[]), Stage::Cfg, 1);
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

    // ---- R track: CFG, local call closure, anchor, the rustc fixture ----

    const GLOBAL: SymbolScope = SymbolScope::Dynamic;
    const HIDDEN: SymbolScope = SymbolScope::Linkage;
    const LOCAL: SymbolScope = SymbolScope::Compilation;

    struct Def<'a> {
        name: &'a str,
        section: usize,
        value: u64,
        size: u64,
        scope: SymbolScope,
    }
    fn def(name: &str, section: usize, value: u64, size: u64, scope: SymbolScope) -> Def<'_> {
        Def {
            name,
            section,
            value,
            size,
            scope,
        }
    }

    struct Rel<'a> {
        section: usize,
        offset: u64,
        symbol: &'a str,
        addend: i64,
        r_type: u32,
    }
    fn rel(section: usize, offset: u64, symbol: &str, addend: i64, r_type: u32) -> Rel<'_> {
        Rel {
            section,
            offset,
            symbol,
            addend,
            r_type,
        }
    }
    fn plt32(section: usize, offset: u64, symbol: &str, addend: i64) -> Rel<'_> {
        rel(section, offset, symbol, addend, oelf::R_X86_64_PLT32)
    }

    /// ELF with one `.text.sN` section per entry of `sections`, function
    /// symbols `defs`, undefined function symbols
    /// `externs`, relocations `relocs` against them by name and, optionally, an
    /// anchor `(name, target function)`: an 8-byte data symbol in
    /// `.data.rel.ro.<name>` with an `R_X86_64_64` to the target at addend 0.
    fn build(
        sections: &[&[u8]],
        defs: &[Def<'_>],
        externs: &[&str],
        relocs: &[Rel<'_>],
        anchor: Option<(&str, &str)>,
    ) -> Vec<u8> {
        let mut o = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
        let ids: Vec<_> = sections
            .iter()
            .enumerate()
            .map(|(i, code)| {
                let s = o.add_section(
                    vec![],
                    format!(".text.s{i}").into_bytes(),
                    SectionKind::Text,
                );
                o.append_section_data(s, code, 16);
                s
            })
            .collect();
        let mut syms = HashMap::new();
        for d in defs {
            let id = o.add_symbol(Symbol {
                name: d.name.as_bytes().to_vec(),
                value: d.value,
                size: d.size,
                kind: SymbolKind::Text,
                scope: d.scope,
                weak: false,
                section: SymbolSection::Section(ids[d.section]),
                flags: SymbolFlags::None,
            });
            syms.insert(d.name, id);
        }
        for &name in externs {
            let id = o.add_symbol(Symbol {
                name: name.as_bytes().to_vec(),
                value: 0,
                size: 0,
                kind: SymbolKind::Text,
                scope: GLOBAL,
                weak: false,
                section: SymbolSection::Undefined,
                flags: SymbolFlags::None,
            });
            syms.insert(name, id);
        }
        for r in relocs {
            o.add_relocation(
                ids[r.section],
                Relocation {
                    offset: r.offset,
                    symbol: syms[r.symbol],
                    addend: r.addend,
                    flags: RelocationFlags::Elf { r_type: r.r_type },
                },
            )
            .unwrap();
        }
        if let Some((name, target)) = anchor {
            let d = o.add_section(
                vec![],
                format!(".data.rel.ro.{name}").into_bytes(),
                SectionKind::Data,
            );
            o.append_section_data(d, &[0; 8], 8);
            o.add_symbol(Symbol {
                name: name.as_bytes().to_vec(),
                value: 0,
                size: 8,
                kind: SymbolKind::Data,
                scope: GLOBAL,
                weak: false,
                section: SymbolSection::Section(d),
                flags: SymbolFlags::None,
            });
            o.add_relocation(
                d,
                Relocation {
                    offset: 0,
                    symbol: syms[target],
                    addend: 0,
                    flags: RelocationFlags::Elf {
                        r_type: oelf::R_X86_64_64,
                    },
                },
            )
            .unwrap();
        }
        o.write().unwrap()
    }

    fn single(code: &[u8], scope: SymbolScope) -> Vec<u8> {
        build(
            &[code],
            &[def(SYM, 0, 0, code.len() as u64, scope)],
            &[],
            &[],
            None,
        )
    }
    fn cat(parts: &[&[u8]]) -> Vec<u8> {
        parts.concat()
    }
    fn jcc(op: u8, rel: i32) -> Vec<u8> {
        cat(&[&[0x0f, op], &rel.to_le_bytes()])
    }
    fn jb(rel: i32) -> Vec<u8> {
        jcc(0x82, rel)
    }
    fn jae(rel: i32) -> Vec<u8> {
        jcc(0x83, rel)
    }
    fn jmp8(rel: i8) -> Vec<u8> {
        vec![0xeb, rel.to_le_bytes()[0]]
    }
    fn call(rel: i32) -> Vec<u8> {
        cat(&[&[0xe8], &rel.to_le_bytes()])
    }
    fn vzu() -> Vec<u8> {
        enc(FormId::Vzeroupper, [None; 4])
    }

    type E = (usize, u64, Option<u64>, EdgeKind);
    fn edges(l: &Lifted) -> Vec<E> {
        l.edges()
            .iter()
            .map(|e| (e.function(), e.from(), e.to(), e.kind()))
            .collect()
    }
    fn symbols(l: &Lifted) -> Vec<&str> {
        l.functions().iter().map(Function::symbol).collect()
    }
    /// ELF section index of the function symbol `name` (relocation sections
    /// sit between the text sections, so indices are not `N + 1`).
    fn section_of(file: &[u8], name: &str) -> usize {
        use object::{Object as _, ObjectSymbol as _};
        let f = object::File::parse(file).unwrap();
        let s = f.symbols().find(|s| s.name() == Ok(name)).unwrap();
        s.section_index().unwrap().0
    }
    fn stage_of(file: &[u8]) -> Stage {
        checked(file, Selector::Symbol(SYM)).unwrap_err().stage
    }

    #[test]
    fn lifts_forward_branches_and_an_unconditional_jump() {
        // 0: jb 11   6: vzeroupper   9: jmp 11   11: ret
        let code = cat(&[&jb(5), &vzu(), &jmp8(0), &ret()]);
        let l = checked(&single(&code, GLOBAL), Selector::Symbol(SYM)).unwrap();
        let ids: Vec<_> = l.functions()[0]
            .insts()
            .iter()
            .map(|i| i.inst().id())
            .collect();
        assert_eq!(
            ids,
            [
                FormId::JbRel32,
                FormId::Vzeroupper,
                FormId::JmpRel8,
                FormId::Ret
            ]
        );
        assert_eq!(
            edges(&l),
            [
                (0, 0, Some(11), EdgeKind::Branch),
                (0, 0, Some(6), EdgeKind::Fallthrough),
                (0, 6, Some(9), EdgeKind::Fallthrough),
                (0, 9, Some(11), EdgeKind::Branch),
                (0, 11, None, EdgeKind::Return),
            ]
        );
        assert!(l.fixups().is_empty());
    }

    #[test]
    fn preserves_a_loop_without_claiming_termination() {
        // 0: vzeroupper   3: jae 0   9: ret
        let code = cat(&[&vzu(), &jae(-9), &ret()]);
        let l = checked(&single(&code, GLOBAL), Selector::Symbol(SYM)).unwrap();
        assert_eq!(
            edges(&l),
            [
                (0, 0, Some(3), EdgeKind::Fallthrough),
                (0, 3, Some(0), EdgeKind::Branch),
                (0, 3, Some(9), EdgeKind::Fallthrough),
                (0, 9, None, EdgeKind::Return),
            ]
        );
    }

    #[test]
    fn branch_target_inside_an_instruction_is_rejected() {
        // jb 7 lands inside the vzeroupper at 6..9.
        let code = cat(&[&jb(1), &vzu(), &ret()]);
        fails(&single(&code, GLOBAL), Stage::Cfg, 0);
        // jb 3 lands inside the jb itself.
        let code = cat(&[&jb(-3), &ret()]);
        fails(&single(&code, GLOBAL), Stage::Cfg, 0);
    }

    #[test]
    fn branch_displacement_arithmetic_is_checked() {
        // next_pc is 6: i32::MIN and -7 go below zero, the others past the end.
        for rel in [i32::MIN, -7, 1000, i32::MAX] {
            let code = cat(&[&jb(rel), &ret()]);
            fails(&single(&code, GLOBAL), Stage::Cfg, 0);
        }
    }

    #[test]
    fn branch_into_a_neighbouring_function_is_rejected() {
        // `other` is 0..1 and SYM is 1..8: jb 0 leaves SYM's extent.
        let blob = cat(&[&ret(), &jb(-7), &ret()]);
        let file = build(
            &[&blob],
            &[def("other", 0, 0, 1, LOCAL), def(SYM, 0, 1, 7, GLOBAL)],
            &[],
            &[],
            None,
        );
        fails(&file, Stage::Cfg, 1);
    }

    #[test]
    fn falling_off_after_a_conditional_branch_is_rejected() {
        // 0: jae 7   6: ret   7: jb 6   13: end of the extent
        let code = cat(&[&jae(1), &ret(), &jb(-7)]);
        fails(&single(&code, GLOBAL), Stage::Cfg, 7);
    }

    #[test]
    fn unreachable_bytes_are_a_data_island() {
        fails(&single(&cat(&[&ret(), &vzu()]), GLOBAL), Stage::Cfg, 1);
        // jmp over the first ret to the second.
        let code = cat(&[&jmp8(1), &ret(), &ret()]);
        fails(&single(&code, GLOBAL), Stage::Cfg, 2);
    }

    #[test]
    fn an_extent_without_a_ret_is_rejected() {
        // jmp . (reachable, never returns)
        fails(&single(&jmp8(-2), GLOBAL), Stage::Cfg, 0);
    }

    #[test]
    fn lifts_a_local_call_closure() {
        for (r_type, kind) in [
            (oelf::R_X86_64_PLT32, RelocKind::Plt32),
            (oelf::R_X86_64_PC32, RelocKind::Pc32),
        ] {
            let main = cat(&[&call(0), &ret()]);
            let file = build(
                &[&main, &ret()],
                &[def(SYM, 0, 0, 6, GLOBAL), def("g", 1, 0, 1, LOCAL)],
                &[],
                &[rel(0, 1, "g", -4, r_type)],
                None,
            );
            let l = checked(&file, Selector::Symbol(SYM)).unwrap();
            assert_eq!(symbols(&l), [SYM, "g"]);
            assert_eq!(
                edges(&l),
                [
                    (0, 0, Some(0), EdgeKind::Call),
                    (0, 0, Some(5), EdgeKind::Fallthrough),
                    (0, 5, None, EdgeKind::Return),
                    (1, 0, None, EdgeKind::Return),
                ]
            );
            assert_eq!(l.fixups().len(), 1);
            assert_eq!(l.fixups()[0].kind(), kind);
            assert_eq!(l.functions()[0].insts()[0].fixup(), Some(0));
            assert_eq!(l.functions()[0].insts()[0].inst().id(), FormId::CallRel32);
            assert_eq!(l.functions()[0].section(), section_of(&file, SYM));
            assert_eq!(l.functions()[1].section(), section_of(&file, "g"));
            assert!(l.data().is_empty());
        }
    }

    #[test]
    fn functions_are_in_file_order_and_each_callee_is_lifted_once() {
        // File order h, g, main. main calls g then h; g calls h.
        let main = cat(&[&call(0), &call(0), &ret()]);
        let g = cat(&[&call(0), &ret()]);
        let file = build(
            &[&ret(), &g, &main],
            &[
                def("h", 0, 0, 1, LOCAL),
                def("g", 1, 0, 6, LOCAL),
                def(SYM, 2, 0, 11, GLOBAL),
            ],
            &[],
            &[
                plt32(2, 1, "g", -4),
                plt32(2, 6, "h", -4),
                plt32(1, 1, "h", -4),
            ],
            None,
        );
        let l = checked(&file, Selector::Symbol(SYM)).unwrap();
        assert_eq!(symbols(&l), ["h", "g", SYM]);
        let calls: Vec<_> = edges(&l)
            .into_iter()
            .filter(|e| e.3 == EdgeKind::Call)
            .collect();
        assert_eq!(
            calls,
            [
                (1, 0, Some(0), EdgeKind::Call),
                (2, 0, Some(0), EdgeKind::Call),
                (2, 5, Some(0), EdgeKind::Call),
            ]
        );
        // Fixups are ordered by (section, offset); instructions index them.
        assert_eq!(l.fixups().len(), 3);
        assert_eq!(l.functions()[1].insts()[0].fixup(), Some(0));
        assert_eq!(l.functions()[2].insts()[0].fixup(), Some(1));
        assert_eq!(l.functions()[2].insts()[1].fixup(), Some(2));
    }

    #[test]
    fn a_call_without_a_fixup_uses_its_displacement() {
        // main 0..6 calls g at 16 in the same section: 5 + 11.
        let blob = cat(&[&call(11), &ret(), &[0xcc; 10], &ret()]);
        let file = build(
            &[&blob],
            &[def(SYM, 0, 0, 6, GLOBAL), def("g", 0, 16, 1, LOCAL)],
            &[],
            &[],
            None,
        );
        let l = checked(&file, Selector::Symbol(SYM)).unwrap();
        assert_eq!(symbols(&l), [SYM, "g"]);
        assert_eq!(
            edges(&l),
            [
                (0, 0, Some(16), EdgeKind::Call),
                (0, 0, Some(5), EdgeKind::Fallthrough),
                (0, 5, None, EdgeKind::Return),
                (1, 16, None, EdgeKind::Return),
            ]
        );
        assert!(l.fixups().is_empty());
    }

    #[test]
    fn recursion_is_rejected() {
        // Through a PLT32 to its own (hidden) entry.
        let code = cat(&[&call(0), &ret()]);
        let file = build(
            &[&code],
            &[def(SYM, 0, 0, 6, HIDDEN)],
            &[],
            &[plt32(0, 1, SYM, -4)],
            None,
        );
        let e = fails(&file, Stage::Cfg, 0);
        assert!(e.reason.contains("recursion"), "{e}");
        // Through its own displacement.
        let code = cat(&[&call(-5), &ret()]);
        fails(&single(&code, GLOBAL), Stage::Cfg, 0);
        // main -> a -> b -> a.
        let c = cat(&[&call(0), &ret()]);
        let file = build(
            &[&c, &c, &c],
            &[
                def(SYM, 0, 0, 6, GLOBAL),
                def("a", 1, 0, 6, LOCAL),
                def("b", 2, 0, 6, LOCAL),
            ],
            &[],
            &[
                plt32(0, 1, "a", -4),
                plt32(1, 1, "b", -4),
                plt32(2, 1, "a", -4),
            ],
            None,
        );
        let e = fails(&file, Stage::Cfg, 0);
        assert_eq!(e.section, section_of(&file, "b"), "{e}");
    }

    #[test]
    fn a_call_into_a_functions_interior_is_rejected() {
        // g (16..22) calls its own tail at 21; g is a hole before its call is
        // resolved.
        let g = cat(&[&call(0), &ret()]);
        let blob = cat(&[&call(11), &ret(), &[0xcc; 10], &g]);
        let file = build(
            &[&blob],
            &[def(SYM, 0, 0, 6, GLOBAL), def("g", 0, 16, 6, LOCAL)],
            &[],
            &[],
            None,
        );
        let e = fails(&file, Stage::Cfg, 16);
        assert!(e.reason.contains("interior"), "{e}");
    }

    #[test]
    fn a_call_fixup_to_a_non_entry_is_rejected() {
        // S + A + 4 = 3: the ret inside g.
        let main = cat(&[&call(0), &ret()]);
        let g = cat(&[&vzu(), &ret()]);
        let file = build(
            &[&main, &g],
            &[def(SYM, 0, 0, 6, GLOBAL), def("g", 1, 0, 4, LOCAL)],
            &[],
            &[plt32(0, 1, "g", -1)],
            None,
        );
        assert_eq!(stage_of(&file), Stage::Elf);
    }

    #[test]
    fn unresolved_and_external_calls_are_rejected() {
        let main = cat(&[&call(0), &ret()]);
        // Undefined symbol.
        let file = build(
            &[&main],
            &[def(SYM, 0, 0, 6, GLOBAL)],
            &["ext"],
            &[plt32(0, 1, "ext", -4)],
            None,
        );
        assert_eq!(stage_of(&file), Stage::Elf);
        // A displacement that lands on padding no function names.
        let blob = cat(&[&call(3), &ret(), &[0xcc; 4]]);
        let file = build(&[&blob], &[def(SYM, 0, 0, 6, GLOBAL)], &[], &[], None);
        assert_eq!(stage_of(&file), Stage::Elf);
        // A default-visibility global callee can be interposed.
        let file = build(
            &[&main, &ret()],
            &[def(SYM, 0, 0, 6, GLOBAL), def("g", 1, 0, 1, GLOBAL)],
            &[],
            &[plt32(0, 1, "g", -4)],
            None,
        );
        assert_eq!(stage_of(&file), Stage::Elf);
    }

    #[test]
    fn a_callee_must_be_a_well_formed_returning_function() {
        let main = cat(&[&call(0), &ret()]);
        // A callee that never returns, and one that falls off its end.
        for g in [jmp8(-2), vzu()] {
            let file = build(
                &[&main, &g],
                &[
                    def(SYM, 0, 0, 6, GLOBAL),
                    def("g", 1, 0, g.len() as u64, LOCAL),
                ],
                &[],
                &[plt32(0, 1, "g", -4)],
                None,
            );
            let e = fails(&file, Stage::Cfg, 0);
            assert_eq!(e.section, section_of(&file, "g"), "{e}");
        }
    }

    #[test]
    fn call_fixups_must_be_exactly_the_rel32_field_of_a_call() {
        let mk = |code: &[u8], relocs: &[Rel<'_>]| {
            build(
                &[code, &ret()],
                &[
                    def(SYM, 0, 0, code.len() as u64, GLOBAL),
                    def("g", 1, 0, 1, LOCAL),
                ],
                &[],
                relocs,
                None,
            )
        };
        // One byte late: still inside the instruction, not the rel32 field.
        let main = cat(&[&call(0), &ret()]);
        fails(&mk(&main, &[plt32(0, 2, "g", -4)]), Stage::Elf, 0);
        // A non-zero prelink displacement.
        let main = cat(&[&call(1), &ret()]);
        fails(&mk(&main, &[plt32(0, 1, "g", -4)]), Stage::Elf, 0);
        // A relocated conditional branch.
        let main = cat(&[&jb(0), &ret()]);
        fails(&mk(&main, &[plt32(0, 2, "g", -4)]), Stage::Elf, 0);
    }

    #[test]
    fn call_and_rip_fixups_must_agree_with_their_target_kind() {
        // A call whose relocation targets a constant.
        let code = cat(&[&call(0), &ret()]);
        fails(&object(&code, None, &[(1, -4)]), Stage::Cfg, 0);
        // A RIP-relative operand whose relocation targets a function.
        let main = cat(&[&mulss(), &ret()]);
        let field = main.len() as u64 - 1 - 4;
        let file = build(
            &[&main, &ret()],
            &[
                def(SYM, 0, 0, main.len() as u64, GLOBAL),
                def("g", 1, 0, 1, LOCAL),
            ],
            &[],
            &[rel(0, field, "g", -4, oelf::R_X86_64_PC32)],
            None,
        );
        fails(&file, Stage::Elf, 0);
    }

    #[test]
    fn anchor_and_symbol_selectors_lift_the_same_closure() {
        let main = cat(&[&call(0), &ret()]);
        let file = build(
            &[&main, &ret()],
            &[def(SYM, 0, 0, 6, GLOBAL), def("g", 1, 0, 1, LOCAL)],
            &[],
            &[plt32(0, 1, "g", -4)],
            Some(("ANCH", SYM)),
        );
        let by_sym = checked(&file, Selector::Symbol(SYM)).unwrap();
        let by_anchor = checked(&file, Selector::Anchor("ANCH")).unwrap();
        assert_eq!(by_sym.functions(), by_anchor.functions());
        assert_eq!(by_sym.edges(), by_anchor.edges());
        assert_eq!(by_sym.data(), by_anchor.data());
        assert_eq!(by_sym.sha256(), by_anchor.sha256());
        // The anchor fixup follows the hole fixups and belongs to no instruction.
        assert_eq!(by_sym.fixups().len(), 1);
        assert_eq!(by_anchor.fixups().len(), 2);
        assert_eq!(&by_anchor.fixups()[..1], by_sym.fixups());
        let a = &by_anchor.fixups()[1];
        assert_eq!((a.kind(), a.offset(), a.addend()), (RelocKind::Abs64, 0, 0));
        assert_eq!(a.target(), Some((section_of(&file, SYM), 0)));
        assert!(by_anchor
            .functions()
            .iter()
            .flat_map(Function::insts)
            .all(|i| i.fixup().is_none_or(|x| x == 0)));
        let e = checked(&file, Selector::Anchor("NOPE")).unwrap_err();
        assert_eq!(e.stage, Stage::Elf, "{e}");
    }

    const FIXTURE_SYM: &str =
        "_RNvNtCs7pmmUuFTLJr_14pm_cpu_fixture7x86_51224mq4g128v2_row_dot_cached";

    fn fixture() -> Vec<u8> {
        std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/qt53.o"
        ))
        .unwrap()
    }
    fn receipt() -> serde_json::Value {
        serde_json::from_slice(
            &std::fs::read(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/fixtures/qt53-forms.json"
            ))
            .unwrap(),
        )
        .unwrap()
    }
    fn hex(b: &[u8]) -> String {
        b.iter().map(|x| format!("{x:02x}")).collect()
    }

    /// The lift of the committed rustc object against its receipt.
    fn check_fixture(l: &Lifted, file: &[u8], anchored: bool) {
        let r = receipt();
        let func = &r["function"];
        assert_eq!(l.functions().len(), 1);
        let f = &l.functions()[0];
        assert_eq!(f.symbol(), FIXTURE_SYM);
        assert_eq!(f.symbol(), func["symbol"].as_str().unwrap());
        assert_eq!(f.section() as u64, func["section_index"].as_u64().unwrap());
        assert_eq!(f.start(), func["st_value"].as_u64().unwrap());
        assert_eq!(f.size(), 1037);
        assert_eq!(f.size(), func["st_size"].as_u64().unwrap());
        assert_eq!(hex(l.sha256()), r["object_sha256"].as_str().unwrap());

        // Every instruction: pc, length and bytes of the receipt; typed bytes
        // tile the whole function.
        let want = r["instructions"].as_array().unwrap();
        assert_eq!(f.insts().len(), 166);
        assert_eq!(
            f.insts().len() as u64,
            r["instruction_count"].as_u64().unwrap()
        );
        assert_eq!(f.insts().len(), want.len());
        let base = func["section_file_offset"].as_u64().unwrap() + f.start();
        let mut typed = 0u64;
        let mut re = Vec::new();
        for (i, w) in f.insts().iter().zip(want) {
            assert_eq!(i.pc(), w["pc"].as_u64().unwrap());
            assert_eq!(u64::from(i.len()), w["len"].as_u64().unwrap());
            let at = (base + i.pc()) as usize;
            let orig = &file[at..at + usize::from(i.len())];
            assert_eq!(hex(orig), w["bytes"].as_str().unwrap());
            let e = encode::one(i.inst()).unwrap();
            assert_eq!(e.as_bytes(), orig);
            re.extend_from_slice(e.as_bytes());
            typed += u64::from(i.len());
        }
        assert_eq!(typed, f.size());

        // Whole-object identity from fresh re-encodings.
        let image = elf::extract(file, Selector::Symbol(FIXTURE_SYM)).unwrap();
        assert_eq!(image.splice(&[&re]).unwrap(), file);

        // The five receipt branches; jb/jae also fall through, jmp does not.
        let branches: Vec<(u64, u64)> = r["branches"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| {
                let text = b["text"].as_str().unwrap();
                let target = text.split_whitespace().nth(1).unwrap();
                (
                    b["pc"].as_u64().unwrap(),
                    u64::from_str_radix(target.trim_start_matches("0x"), 16).unwrap(),
                )
            })
            .collect();
        assert_eq!(
            branches,
            [
                (14, 1019),
                (650, 80),
                (659, 1015),
                (1029, 665),
                (1035, 1015)
            ]
        );
        let got: Vec<(u64, u64)> = l
            .edges()
            .iter()
            .filter(|e| e.kind() == EdgeKind::Branch)
            .map(|e| (e.from(), e.to().unwrap()))
            .collect();
        assert_eq!(got, branches);
        let kinds_at = |pc: u64| -> Vec<EdgeKind> {
            l.edges()
                .iter()
                .filter(|e| e.from() == pc)
                .map(Edge::kind)
                .collect()
        };
        for &(pc, _) in &branches[..4] {
            assert_eq!(kinds_at(pc), [EdgeKind::Branch, EdgeKind::Fallthrough]);
        }
        assert_eq!(kinds_at(1035), [EdgeKind::Branch]);
        assert_eq!(kinds_at(1018), [EdgeKind::Return]);
        // 164 fallthroughs (all but the ret and the jmp), 5 branches, 1 return.
        assert_eq!(l.edges().len(), 170);
        assert!(l.edges().iter().all(|e| e.kind() != EdgeKind::Call));

        // The four RIP-relative constants of the receipt, then the anchor.
        let rip: Vec<_> = r["fixups"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|x| x["section"] == "function")
            .collect();
        assert_eq!(rip.len(), 4);
        assert_eq!(l.fixups().len(), 4 + usize::from(anchored));
        for (got, want) in l.fixups().iter().zip(&rip) {
            assert_eq!(got.kind(), RelocKind::Pc32);
            assert_eq!(got.offset(), want["offset"].as_u64().unwrap());
            assert_eq!(got.symbol(), want["symbol"].as_str().unwrap());
            assert_eq!(got.addend(), want["addend"].as_i64().unwrap());
        }
        let attached: Vec<_> = f.insts().iter().filter_map(LiftedInst::fixup).collect();
        assert_eq!(attached, [0, 1, 2, 3]);
        if anchored {
            let a = &l.fixups()[4];
            assert_eq!((a.kind(), a.offset(), a.addend()), (RelocKind::Abs64, 0, 0));
            assert_eq!(a.target(), Some((f.section(), f.start())));
        }
    }

    #[test]
    fn the_rustc_fixture_lifts_by_anchor_and_by_symbol() {
        let file = fixture();
        let by_anchor = checked(&file, Selector::Anchor("PM_CPU_QT53")).unwrap();
        let by_sym = checked(&file, Selector::Symbol(FIXTURE_SYM)).unwrap();
        check_fixture(&by_anchor, &file, true);
        check_fixture(&by_sym, &file, false);
        assert_eq!(by_anchor.functions(), by_sym.functions());
        assert_eq!(by_anchor.edges(), by_sym.edges());
        assert_eq!(by_anchor.data(), by_sym.data());
        assert_eq!(&by_anchor.fixups()[..4], by_sym.fixups());
    }

    #[test]
    fn a_displaced_fixture_branch_is_a_cfg_error() {
        // The jb at pc 14 is 0f 82 rel32 (rel32 at pc 16..20), target 1019.
        let r = receipt();
        let base = r["function"]["section_file_offset"].as_u64().unwrap() as usize;
        let clean = fixture();
        // 1020 is inside the vxorps at 1019; 0x7f_03e7 is far outside.
        for (offset, byte) in [(16, 0xe8), (18, 0x7f)] {
            let mut file = clean.clone();
            file[base + offset] = byte;
            for sel in [
                Selector::Anchor("PM_CPU_QT53"),
                Selector::Symbol(FIXTURE_SYM),
            ] {
                let e = checked(&file, sel).unwrap_err();
                assert_eq!((e.stage, e.pc), (Stage::Cfg, 14), "{e}");
            }
        }
    }
}
