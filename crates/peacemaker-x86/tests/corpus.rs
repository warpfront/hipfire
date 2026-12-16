// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! R-track identity proof on the committed rustc object (design §4 "R
//! acceptance" 1–5, M3). R proves identity only: every byte of the selected
//! extent decodes to a typed instruction, every control edge and relocation is
//! accounted for, and the splice of fresh re-encodings reproduces the whole
//! object. Nothing here authorizes execution, edits or certification.
//!
//! `tests/fixtures/qt53.o` is the golden (`qt53.o.sha256`); `qt53-forms.json`
//! is its M0 receipt (instruction bytes by PC, branches, fixups, mnemonic
//! counts, tool and input hashes). The default tests are hermetic: no rustc,
//! ROCm tool, disassembler or network. Negatives are mutated copies of the
//! golden (patched at offsets derived from the parsed ELF, never guessed) or
//! synthetic `object::write` objects.
//!
//! The ignored test [`qt53_object_regenerates_identically`] is the M0 drift
//! check: it rebuilds the object with the receipt's own rustc command in a
//! fresh directory under `CARGO_TARGET_TMPDIR`, requires the same `rustc -vV`,
//! the same input hashes and the same ROCm tool versions and hashes, and
//! compares bytes. It fails, never skips, when a tool is missing, and never
//! rewrites the golden.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use object::write::{Object as WObject, Relocation, Symbol, SymbolSection};
use object::{
    elf as oelf, Architecture, BinaryFormat, Endianness, Object as _, ObjectSection as _,
    ObjectSymbol as _, RelocationFlags, SectionIndex, SectionKind, SymbolFlags, SymbolKind,
    SymbolScope,
};
use peacemaker_x86::{
    elf, encode, lift, table, Edge, EdgeKind, Error, FormId, GprWidth, Inst, Lifted, Operand, Reg,
    RelocKind, Selector, Stage,
};
use serde_json::Value;
use sha2::{Digest, Sha256};

const OBJ: &[u8] = include_bytes!("fixtures/qt53.o");
const OBJ_SHA256_FILE: &str = include_str!("fixtures/qt53.o.sha256");
const RECEIPT_JSON: &str = include_str!("fixtures/qt53-forms.json");

const ANCHOR: &str = "PM_CPU_QT53";
const FN_SYM: &str = "_RNvNtCs7pmmUuFTLJr_14pm_cpu_fixture7x86_51224mq4g128v2_row_dot_cached";
/// Typed bytes of the selected extent: the function's `st_size`.
const ST_SIZE: u64 = 1037;
const INSTRUCTIONS: usize = 166;

const SELECTORS: [Selector<'static>; 2] = [Selector::Anchor(ANCHOR), Selector::Symbol(FN_SYM)];

// ---------------------------------------------------------------------------
// Receipt.
// ---------------------------------------------------------------------------

struct RInst {
    pc: u64,
    len: u8,
    bytes: Vec<u8>,
    text: String,
}

fn receipt() -> Value {
    serde_json::from_str(RECEIPT_JSON).expect("qt53-forms.json parses")
}

fn receipt_insts(r: &Value) -> Vec<RInst> {
    r["instructions"]
        .as_array()
        .expect("instructions[]")
        .iter()
        .map(|i| RInst {
            pc: i["pc"].as_u64().unwrap(),
            len: u8::try_from(i["len"].as_u64().unwrap()).unwrap(),
            bytes: unhex(i["bytes"].as_str().unwrap()),
            text: i["text"].as_str().unwrap().to_string(),
        })
        .collect()
}

fn unhex(s: &str) -> Vec<u8> {
    assert_eq!(s.len() % 2, 0, "odd hex length in `{s}`");
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).expect("hex byte"))
        .collect()
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn sha256(b: &[u8]) -> [u8; 32] {
    Sha256::digest(b).into()
}

fn mnemonic(text: &str) -> &str {
    text.split_whitespace().next().expect("empty text")
}

/// Branch target of an objdump line `jb 0x3fb <sym+0x3fb>`.
fn branch_target(text: &str) -> u64 {
    let t = text.split_whitespace().nth(1).expect("branch operand");
    u64::from_str_radix(t.strip_prefix("0x").expect("0x target"), 16).expect("hex target")
}

/// The receipt mnemonic of a form (exhaustive: a new form must be named here).
fn form_mnemonic(id: FormId) -> &'static str {
    match id {
        FormId::Vmovdqu64Zm => "vmovdqu64",
        FormId::VpbroadcastdZm => "vpbroadcastd",
        FormId::VpmultishiftqbZZmb => "vpmultishiftqb",
        FormId::VpanddZZZ => "vpandd",
        FormId::Vcvtdq2psZZ => "vcvtdq2ps",
        FormId::Vfmadd231psZZm => "vfmadd231ps",
        FormId::Vextractf64x4YZi => "vextractf64x4",
        FormId::VpxordZZZ => "vpxord",
        FormId::VaddpsYYY | FormId::VaddpsXXX => "vaddps",
        FormId::Vextractf128XYi => "vextractf128",
        FormId::VhaddpsXXX => "vhaddps",
        FormId::Vcvtph2psXm => "vcvtph2ps",
        FormId::VmovshdupXX => "vmovshdup",
        FormId::VmulssXXX | FormId::VmulssXXm => "vmulss",
        FormId::VaddssXXX => "vaddss",
        FormId::Vzeroupper => "vzeroupper",
        FormId::Ret => "ret",
        FormId::MovRm64R64 => "mov",
        FormId::ShrRm64I8 => "shr",
        FormId::CmpRm64I32 | FormId::CmpRm64R64 => "cmp",
        FormId::JbRel32 => "jb",
        FormId::LeaR64M => "lea",
        FormId::VxorpsXXX => "vxorps",
        FormId::XorRm32R32 => "xor",
        FormId::Vmovdqa64Zm => "vmovdqa64",
        FormId::NopRm16 => "nop",
        FormId::Vfmadd132psZZm => "vfmadd132ps",
        FormId::VinsertpsXXXi => "vinsertps",
        FormId::VmovsdXm => "vmovsd",
        FormId::VmulpsXXX => "vmulps",
        FormId::AddRm64I32 | FormId::AddRm64I8 => "add",
        FormId::JaeRel32 => "jae",
        FormId::ShlRm64I8 => "shl",
        FormId::JmpRel8 => "jmp",
        FormId::CallRel32 => "call",
    }
}

// ---------------------------------------------------------------------------
// The golden object: parsed layout and patching.
// ---------------------------------------------------------------------------

const SYM_SIZE: usize = 24;
const RELA_SIZE: usize = 24;

/// File offsets of the structures the negatives patch, read from the parsed
/// ELF.
struct Layout {
    /// Start of the function section's bytes (the function is at `st_value` 0).
    text: usize,
    /// First `Elf64_Rela` of `.rela.text.<fn>`.
    rela_text: usize,
    rela_text_len: usize,
    /// The anchor's single `Elf64_Rela`.
    rela_anchor: usize,
    rela_anchor_len: usize,
    comment: usize,
    shoff: usize,
    /// `Elf64_Sym` entries.
    fn_sym: usize,
    anchor_sym: usize,
    lcpi_sym: usize,
}

fn layout() -> Layout {
    let f = object::File::parse(OBJ).expect("qt53.o parses");
    let range = |name: &str| {
        let (off, len) = f
            .section_by_name(name)
            .unwrap_or_else(|| panic!("no section `{name}`"))
            .file_range()
            .unwrap_or_else(|| panic!("section `{name}` has no file range"));
        (off as usize, len as usize)
    };
    let symtab = range(".symtab").0;
    let sym = |name: &str| {
        let s = f
            .symbols()
            .find(|s| s.name() == Ok(name))
            .unwrap_or_else(|| panic!("no symbol `{name}`"));
        symtab + s.index().0 * SYM_SIZE
    };
    let (rela_text, rela_text_len) = range(&format!(".rela.text.{FN_SYM}"));
    let (rela_anchor, rela_anchor_len) = range(&format!(".rela.data.rel.ro.{ANCHOR}"));
    Layout {
        text: range(&format!(".text.{FN_SYM}")).0,
        rela_text,
        rela_text_len,
        rela_anchor,
        rela_anchor_len,
        comment: range(".comment").0,
        shoff: usize::try_from(u64::from_le_bytes(OBJ[40..48].try_into().unwrap())).unwrap(),
        fn_sym: sym(FN_SYM),
        anchor_sym: sym(ANCHOR),
        lcpi_sym: sym(".LCPI0_1"),
    }
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

/// A copy of the golden with `bytes` written at `at`; the patch must change
/// something.
fn patched(at: usize, bytes: &[u8]) -> Vec<u8> {
    let mut v = OBJ.to_vec();
    assert_ne!(
        &v[at..at + bytes.len()],
        bytes,
        "patch at {at:#x} is a no-op"
    );
    v[at..at + bytes.len()].copy_from_slice(bytes);
    v
}

fn lift_anchor(file: &[u8]) -> Result<Lifted, Error> {
    lift::checked(file, Selector::Anchor(ANCHOR))
}

fn lift_symbol(file: &[u8]) -> Result<Lifted, Error> {
    lift::checked(file, Selector::Symbol(FN_SYM))
}

fn golden() -> Lifted {
    lift_anchor(OBJ).expect("qt53.o lifts by anchor")
}

/// `file` must be rejected at `stage` by every selector.
fn rejected_by_both(file: &[u8], stage: Stage) -> Vec<Error> {
    SELECTORS
        .iter()
        .map(|&sel| {
            let e = lift::checked(file, sel).expect_err("mutated object must not lift");
            assert_eq!(e.stage, stage, "{sel:?}: {e}");
            e
        })
        .collect()
}

fn rejected_anchor(file: &[u8], stage: Stage) -> Error {
    let e = lift_anchor(file).expect_err("mutated object must not lift by anchor");
    assert_eq!(e.stage, stage, "{e}");
    e
}

fn edge_key(e: &Edge) -> (usize, u64, Option<u64>, u8) {
    let k = match e.kind() {
        EdgeKind::Fallthrough => 0,
        EdgeKind::Branch => 1,
        EdgeKind::Call => 2,
        EdgeKind::Return => 3,
    };
    (e.function(), e.from(), e.to(), k)
}

fn sorted_edges(l: &Lifted) -> Vec<(usize, u64, Option<u64>, u8)> {
    let mut v: Vec<_> = l.edges().iter().map(edge_key).collect();
    v.sort_unstable();
    v
}

/// `(pc, len, bytes)` of every lifted instruction, bytes read from `file`.
fn byte_map(l: &Lifted, file: &[u8], text: usize) -> Vec<(u64, u8, Vec<u8>)> {
    l.functions()[0]
        .insts()
        .iter()
        .map(|i| {
            let at = text + usize::try_from(i.pc()).unwrap();
            (
                i.pc(),
                i.len(),
                file[at..at + usize::from(i.len())].to_vec(),
            )
        })
        .collect()
}

fn receipt_map(r: &[RInst]) -> Vec<(u64, u8, Vec<u8>)> {
    r.iter().map(|i| (i.pc, i.len, i.bytes.clone())).collect()
}

/// Fresh re-encodings of the lifted function, spliced into `file`.
fn reencoded_splice(l: &Lifted, file: &[u8]) -> Vec<u8> {
    let image = elf::extract(file, Selector::Anchor(ANCHOR)).expect("extract by anchor");
    assert_eq!(image.holes().len(), 1);
    let re: Vec<u8> = l.functions()[0]
        .insts()
        .iter()
        .flat_map(|i| {
            encode::one(i.inst())
                .expect("re-encode")
                .as_bytes()
                .to_vec()
        })
        .collect();
    image.splice(&[&re]).expect("splice")
}

// ---------------------------------------------------------------------------
// Positive: the golden, its receipt, identity.
// ---------------------------------------------------------------------------

#[test]
fn object_hash_matches_the_golden_and_the_receipt() {
    let r = receipt();
    let digest = hex(&sha256(OBJ));
    let mut fields = OBJ_SHA256_FILE.split_whitespace();
    assert_eq!(fields.next(), Some(digest.as_str()), "qt53.o.sha256");
    assert_eq!(fields.next(), Some("qt53.o"));
    assert_eq!(fields.next(), None);
    assert_eq!(r["object_sha256"].as_str(), Some(digest.as_str()));
    assert_eq!(r["object_bytes"].as_u64(), Some(OBJ.len() as u64));
    assert_eq!(r["object"].as_str(), Some("qt53.o"));
    assert_eq!(r["schema"].as_str(), Some("pm-x86-qt53-forms/1"));
    assert_eq!(r["function"]["symbol"].as_str(), Some(FN_SYM));
    assert_eq!(r["function"]["st_size"].as_u64(), Some(ST_SIZE));
    assert_eq!(r["instruction_count"].as_u64(), Some(INSTRUCTIONS as u64));
    assert_eq!(r["anchor"]["symbol"].as_str(), Some(ANCHOR));
    // rustc inlined everything at this pin: R6 runs on synthetic fixtures.
    assert!(r["call_instructions"].as_array().unwrap().is_empty());
    assert!(r["resolved_calls"].as_array().unwrap().is_empty());
}

#[test]
fn parsed_layout_matches_the_receipt() {
    let r = receipt();
    let l = layout();
    assert_eq!(
        l.text as u64,
        r["function"]["section_file_offset"].as_u64().unwrap()
    );
    assert_eq!(l.rela_text_len, 4 * RELA_SIZE);
    assert_eq!(l.rela_anchor_len, RELA_SIZE);
    // fn symbol: STT_FUNC size st_size in the receipt's section.
    let size = u64_at(OBJ, l.fn_sym + 16);
    assert_eq!(size, ST_SIZE);
    assert_eq!(
        u64::from(u16::from_le_bytes(
            OBJ[l.fn_sym + 6..l.fn_sym + 8].try_into().unwrap()
        )),
        r["function"]["section_index"].as_u64().unwrap()
    );
    // anchor: STT_OBJECT size 8, one R_X86_64_64 at addend 0.
    assert_eq!(OBJ[l.anchor_sym + 4] & 0xf, oelf::STT_OBJECT);
    assert_eq!(u64_at(OBJ, l.anchor_sym + 16), 8);
    assert_eq!(u64_at(OBJ, l.rela_anchor), 0);
    assert_eq!(u32_at(OBJ, l.rela_anchor + 8), oelf::R_X86_64_64);
    assert_eq!(u64_at(OBJ, l.rela_anchor + 16), 0);
    // the four PC32 fields of the receipt, addend -4.
    let offs: Vec<u64> = (0..4).map(|i| u64_at(OBJ, l.rela_text + i * 24)).collect();
    assert_eq!(offs, [47, 57, 691, 712]);
    for i in 0..4 {
        assert_eq!(u32_at(OBJ, l.rela_text + i * 24 + 8), oelf::R_X86_64_PC32);
        assert_eq!(u64_at(OBJ, l.rela_text + i * 24 + 16) as i64, -4);
    }
}

#[test]
fn lifts_one_function_whose_typed_bytes_equal_st_size() {
    let r = receipt();
    let l = golden();
    assert_eq!(l.functions().len(), 1);
    let f = &l.functions()[0];
    assert_eq!(f.symbol(), FN_SYM);
    assert_eq!(f.start(), 0);
    assert_eq!(
        f.section() as u64,
        r["function"]["section_index"].as_u64().unwrap()
    );
    assert_eq!(f.size(), ST_SIZE);
    assert_eq!(f.insts().len(), INSTRUCTIONS);
    // Per-extent typed byte count: contiguous, gap-free, exactly st_size.
    let mut pc = 0u64;
    for i in f.insts() {
        assert_eq!(i.pc(), pc);
        pc += u64::from(i.len());
    }
    assert_eq!(pc, ST_SIZE);
    let text = layout().text;
    assert_eq!(
        &f.sha256()[..],
        &sha256(&OBJ[text..text + ST_SIZE as usize])[..]
    );
    assert_eq!(l.sha256(), &sha256(OBJ));
}

#[test]
fn instruction_map_equals_the_receipt() {
    let r = receipt();
    let want = receipt_insts(&r);
    assert_eq!(want.len(), INSTRUCTIONS);
    let text = layout().text;
    for sel in SELECTORS {
        let l = lift::checked(OBJ, sel).unwrap();
        assert_eq!(byte_map(&l, OBJ, text), receipt_map(&want), "{sel:?}");
    }
    // Fresh re-encodings reproduce the receipt bytes instruction by instruction.
    let l = golden();
    for (i, w) in l.functions()[0].insts().iter().zip(&want) {
        let enc = encode::one(i.inst()).unwrap();
        assert_eq!(hex(enc.as_bytes()), hex(&w.bytes), "pc {}", w.pc);
        assert_eq!(usize::from(i.len()), w.bytes.len());
        assert_eq!(
            form_mnemonic(i.inst().id()),
            mnemonic(&w.text),
            "pc {}: {}",
            w.pc,
            w.text
        );
    }
}

#[test]
fn branch_edges_equal_the_receipt() {
    let r = receipt();
    let insts = receipt_insts(&r);
    let starts: Vec<u64> = insts.iter().map(|i| i.pc).collect();
    let branches: Vec<(u64, u64)> = r["branches"]
        .as_array()
        .unwrap()
        .iter()
        .map(|b| {
            (
                b["pc"].as_u64().unwrap(),
                branch_target(b["text"].as_str().unwrap()),
            )
        })
        .collect();
    assert_eq!(branches.len(), 5);
    assert_eq!(
        branches.iter().map(|b| b.0).collect::<Vec<_>>(),
        [14, 650, 659, 1029, 1035]
    );
    // The receipt is self-consistent: branch lines are exactly the jcc/jmp
    // instructions and every target is an instruction start.
    let jumps: Vec<u64> = insts
        .iter()
        .filter(|i| matches!(mnemonic(&i.text), "jb" | "jae" | "jmp"))
        .map(|i| i.pc)
        .collect();
    assert_eq!(jumps, branches.iter().map(|b| b.0).collect::<Vec<_>>());
    for &(_, t) in &branches {
        assert!(
            starts.contains(&t),
            "target {t:#x} is not an instruction start"
        );
    }

    // Expected edge set: fallthrough for everything but ret/jmp, branch edges
    // from the receipt, one return.
    let mut want: Vec<(usize, u64, Option<u64>, u8)> = Vec::new();
    for i in &insts {
        let next = i.pc + u64::from(i.len);
        match mnemonic(&i.text) {
            "ret" => want.push((0, i.pc, None, 3)),
            "jmp" => {}
            _ => want.push((0, i.pc, Some(next), 0)),
        }
    }
    for &(pc, t) in &branches {
        want.push((0, pc, Some(t), 1));
    }
    want.sort_unstable();
    for sel in SELECTORS {
        let l = lift::checked(OBJ, sel).unwrap();
        assert_eq!(sorted_edges(&l), want, "{sel:?}");
        assert_eq!(l.edges().len(), 170);
        let got: Vec<(u64, u64)> = {
            let mut g: Vec<_> = l
                .edges()
                .iter()
                .filter(|e| e.kind() == EdgeKind::Branch)
                .map(|e| (e.from(), e.to().unwrap()))
                .collect();
            g.sort_unstable();
            g
        };
        assert_eq!(got, branches, "{sel:?}");
        assert!(l.edges().iter().all(|e| e.kind() != EdgeKind::Call));
    }
}

#[test]
fn fixups_equal_the_receipt_including_the_anchor() {
    let r = receipt();
    let l = golden();
    let f = &l.functions()[0];
    let file = object::File::parse(OBJ).unwrap();
    let sec_name = |i: usize| {
        file.section_by_index(SectionIndex(i))
            .unwrap()
            .name()
            .unwrap()
            .to_string()
    };

    // The receipt lists every relocation of the object. `.eh_frame` is
    // envelope outside the claim; the rest are the selected extent's
    // relocations and the anchor's.
    let mut want: Vec<(String, u64, RelocKind, String, i64)> = Vec::new();
    let mut envelope = Vec::new();
    for x in r["fixups"].as_array().unwrap() {
        let section = x["section"].as_str().unwrap();
        let kind = match x["type"].as_str().unwrap() {
            "R_X86_64_PC32" => RelocKind::Pc32,
            "R_X86_64_64" => RelocKind::Abs64,
            other => panic!("unexpected receipt relocation {other}"),
        };
        let symbol = match x["symbol"].as_str().unwrap() {
            "function" => FN_SYM,
            s => s,
        };
        let row = (
            section.to_string(),
            x["offset"].as_u64().unwrap(),
            kind,
            symbol.to_string(),
            x["addend"].as_i64().unwrap(),
        );
        if section == ".eh_frame" {
            envelope.push(row);
        } else {
            want.push(row);
        }
    }
    assert_eq!(envelope.len(), 1);
    assert_eq!(want.len(), 5);

    let got: Vec<_> = l
        .fixups()
        .iter()
        .map(|x| {
            let section = if x.section() == f.section() {
                "function".to_string()
            } else {
                sec_name(x.section())
            };
            (
                section,
                x.offset(),
                x.kind(),
                x.symbol().to_string(),
                x.addend(),
            )
        })
        .collect();
    assert_eq!(got, want);

    // Targets: the constants live in the receipt's data sections; the anchor
    // targets the function entry.
    let others = r["other_sections"].as_object().unwrap();
    assert_eq!(l.data().len(), 2);
    for d in l.data() {
        let o = &others[d.name()];
        assert_eq!(d.bytes().len() as u64, o["size"].as_u64().unwrap());
        assert_eq!(d.align(), o["align"].as_u64().unwrap());
        let sec = file.section_by_name(d.name()).unwrap();
        assert_eq!(sec.index().0, d.section());
        assert_eq!(d.bytes(), sec.data().unwrap());
    }
    let data_name = |t: (usize, u64)| {
        let d = l.data().iter().find(|d| d.section() == t.0).unwrap();
        assert_eq!(t.1, 0);
        d.name().to_string()
    };
    for x in &l.fixups()[..4] {
        let want_sec = if x.symbol() == ".rodata" {
            ".rodata"
        } else {
            ".rodata.cst4"
        };
        assert_eq!(data_name(x.target().unwrap()), want_sec);
    }
    let a = &l.fixups()[4];
    assert_eq!(sec_name(a.section()), format!(".data.rel.ro.{ANCHOR}"));
    assert_eq!(a.target(), Some((f.section(), f.start())));

    // Each hole fixup belongs to exactly one instruction, in field order; the
    // anchor belongs to none.
    let attached: Vec<usize> = f.insts().iter().filter_map(|i| i.fixup()).collect();
    assert_eq!(attached, [0, 1, 2, 3]);
    for (x, i) in l.fixups()[..4]
        .iter()
        .zip(f.insts().iter().filter(|i| i.fixup().is_some()))
    {
        assert_eq!(x.offset() + 4, i.next_pc(), "disp32 is the last field");
    }

    // Every RIP-relative operand resolves into its constant section.
    for (ii, i) in f
        .insts()
        .iter()
        .enumerate()
        .filter(|(_, i)| i.fixup().is_some())
    {
        let (d, off) = l
            .rip_target(0, ii)
            .unwrap_or_else(|e| panic!("pc {}: {e}", i.pc()));
        assert!(off < l.data()[d].bytes().len() as u64);
    }
}

#[test]
fn form_counts_match_the_mnemonic_counts() {
    let r = receipt();
    let l = golden();
    let mut by_mnemonic: BTreeMap<&str, u64> = BTreeMap::new();
    let mut by_form: BTreeMap<FormId, u64> = BTreeMap::new();
    for i in l.functions()[0].insts() {
        *by_mnemonic.entry(form_mnemonic(i.inst().id())).or_default() += 1;
        *by_form.entry(i.inst().id()).or_default() += 1;
    }
    let want: BTreeMap<&str, u64> = r["mnemonic_counts"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_u64().unwrap()))
        .collect();
    assert_eq!(by_mnemonic, want);
    assert_eq!(want.values().sum::<u64>(), INSTRUCTIONS as u64);
    // Every M0-witnessed R form occurs; `call rel32` is R6-only.
    for id in FormId::R {
        let n = by_form.get(&id).copied().unwrap_or(0);
        if id == FormId::CallRel32 {
            assert_eq!(n, 0, "the pin has no call");
        } else {
            assert!(n > 0, "R form {id:?} is not witnessed");
        }
    }
    assert_eq!(by_form[&FormId::Ret], 1);
    assert_eq!(by_form[&FormId::VpmultishiftqbZZmb], 24);
    assert_eq!(by_form[&FormId::JbRel32], 3);
    assert_eq!(by_form[&FormId::JaeRel32], 1);
    assert_eq!(by_form[&FormId::JmpRel8], 1);
}

#[test]
fn splice_of_fresh_re_encodings_is_the_whole_object() {
    let l = golden();
    let spliced = reencoded_splice(&l, OBJ);
    assert_eq!(spliced.len(), OBJ.len());
    assert!(spliced == OBJ, "whole-object cmp failed");
    // Same through the symbol selector, and the anchor is not a hole.
    let by_sym = elf::extract(OBJ, Selector::Symbol(FN_SYM)).unwrap();
    assert!(by_sym.anchor().is_none());
    let by_anchor = elf::extract(OBJ, Selector::Anchor(ANCHOR)).unwrap();
    let a = by_anchor.anchor().expect("anchor relocation");
    assert_eq!((a.kind(), a.offset(), a.addend()), (RelocKind::Abs64, 0, 0));
    assert_eq!(by_anchor.holes().len(), 1);
    assert_eq!(by_anchor.holes()[0].file_offset(), layout().text as u64);
    assert_eq!(by_anchor.holes()[0].size(), ST_SIZE);
    assert_eq!(by_anchor.fixups(), by_sym.fixups());
    assert_eq!(by_anchor.data(), by_sym.data());
    let re: Vec<u8> = l.functions()[0]
        .insts()
        .iter()
        .flat_map(|i| encode::one(i.inst()).unwrap().as_bytes().to_vec())
        .collect();
    assert_eq!(re.len() as u64, ST_SIZE);
    assert_eq!(sha256(&re), *l.functions()[0].sha256());
}

#[test]
fn symbol_selector_lifts_the_same_function() {
    let a = lift_anchor(OBJ).unwrap();
    let s = lift_symbol(OBJ).unwrap();
    assert_eq!(a.functions(), s.functions());
    assert_eq!(a.edges(), s.edges());
    assert_eq!(a.data(), s.data());
    assert_eq!(a.sha256(), s.sha256());
    // The anchor fixup follows the four hole fixups; it is only an anchor
    // lift's.
    assert_eq!(s.fixups().len(), 4);
    assert_eq!(a.fixups().len(), 5);
    assert_eq!(&a.fixups()[..4], s.fixups());
    assert_eq!(a.fixups()[4].kind(), RelocKind::Abs64);
    // Lifting is deterministic.
    assert_eq!(a, lift_anchor(OBJ).unwrap());
}

#[test]
fn bytes_outside_the_extent_are_envelope() {
    // `.comment` is outside the claim: changing it is not a lift error, and
    // the whole-object hash (hence the whole-object cmp) records the change.
    let l = layout();
    let file = patched(l.comment, b"X");
    let lifted = lift_anchor(&file).expect("envelope bytes are not typed");
    assert_eq!(lifted.functions(), golden().functions());
    assert_ne!(lifted.sha256(), golden().sha256());
    assert!(reencoded_splice(&lifted, &file) == file);
    assert!(reencoded_splice(&lifted, &file) != OBJ);
}

// ---------------------------------------------------------------------------
// Negative: control flow.
// ---------------------------------------------------------------------------

#[test]
fn branch_into_an_instruction_is_rejected() {
    // jb at pc 14 is 0f 82 rel32 (rel32 at pc 16..20). Aim it one byte into the
    // first multi-byte instruction at or after pc 100.
    let r = receipt();
    let insts = receipt_insts(&r);
    let victim = insts.iter().find(|i| i.pc >= 100 && i.len >= 2).unwrap();
    let target = victim.pc + 1;
    assert!(insts.iter().all(|i| i.pc != target));
    let rel = i32::try_from(target as i64 - 20).unwrap();
    let file = patched(layout().text + 16, &rel.to_le_bytes());
    for e in rejected_by_both(&file, Stage::Cfg) {
        assert_eq!(e.pc, 14, "{e}");
    }
}

#[test]
fn branch_out_of_the_extent_is_rejected() {
    let text = layout().text;
    // jb 0x7fffff00 and a backwards jump below the function start.
    for rel in [0x7fff_ff00_i32, -100] {
        let file = patched(text + 16, &rel.to_le_bytes());
        for e in rejected_by_both(&file, Stage::Cfg) {
            assert_eq!(e.pc, 14, "{e}");
        }
    }
    // The final `jmp` (eb ea at pc 1035) turned into `jmp .+0`: its target is
    // the extent end, which is no instruction.
    let file = patched(text + 1036, &[0x00]);
    for e in rejected_by_both(&file, Stage::Cfg) {
        assert_eq!(e.pc, 1035, "{e}");
    }
}

#[test]
fn falling_off_the_extent_is_rejected() {
    // The final `jmp rel8` (eb ea) replaced by `xor eax, eax` (31 c0): the last
    // instruction no longer ends the extent.
    let file = patched(layout().text + 1035, &[0x31, 0xc0]);
    for e in rejected_by_both(&file, Stage::Cfg) {
        assert_eq!(e.pc, 1035, "{e}");
    }
}

#[test]
fn indirect_control_transfer_bytes_are_rejected() {
    // call rax / jmp rax in place of the final jmp: no such rows exist.
    for bytes in [[0xff, 0xd0], [0xff, 0xe0]] {
        let file = patched(layout().text + 1035, &bytes);
        for e in rejected_by_both(&file, Stage::Decode) {
            assert_eq!(e.pc, 1035, "{e}");
        }
    }
    // The same through synthetic objects, including `call [rip+x]` and
    // `jmp [rax]`.
    for code in [
        vec![0xff, 0xd0, 0xc3],
        vec![0xff, 0x15, 0, 0, 0, 0, 0xc3],
        vec![0xff, 0x20, 0xc3],
    ] {
        let file = build(
            &[&code],
            &[def("f", 0, 0, code.len() as u64, GLOBAL)],
            &[],
            &[],
            None,
        );
        let e = lift::checked(&file, Selector::Symbol("f")).unwrap_err();
        assert_eq!((e.stage, e.pc), (Stage::Decode, 0), "{e}");
    }
}

// ---------------------------------------------------------------------------
// Negative: extent, ELF header, anchor, relocations.
// ---------------------------------------------------------------------------

#[test]
fn truncated_objects_are_rejected() {
    let l = layout();
    for len in [
        0,
        16,
        63,
        64,
        l.text + 500,
        l.shoff,
        l.shoff + 63,
        OBJ.len() - 64,
        OBJ.len() - 1,
    ] {
        rejected_by_both(&OBJ[..len], Stage::Elf);
    }
}

#[test]
fn symbol_extent_must_match_the_bytes() {
    let l = layout();
    // One byte short: the final `jmp rel8` is cut and no longer decodes.
    let short = patched(l.fn_sym + 16, &(ST_SIZE - 1).to_le_bytes());
    for sel in SELECTORS {
        let e = lift::checked(&short, sel).unwrap_err();
        assert_eq!((e.stage, e.pc), (Stage::Decode, 1035), "{sel:?}: {e}");
    }
    // One byte long: runs past the end of the section.
    let long = patched(l.fn_sym + 16, &(ST_SIZE + 1).to_le_bytes());
    rejected_by_both(&long, Stage::Elf);
    // st_size 0 selects nothing.
    let zero = patched(l.fn_sym + 16, &0u64.to_le_bytes());
    rejected_by_both(&zero, Stage::Elf);
}

#[test]
fn bad_machine_is_rejected() {
    for machine in [oelf::EM_386, oelf::EM_AARCH64, oelf::EM_NONE] {
        let file = patched(18, &machine.to_le_bytes());
        rejected_by_both(&file, Stage::Elf);
    }
    // Not ET_REL.
    rejected_by_both(&patched(16, &oelf::ET_DYN.to_le_bytes()), Stage::Elf);
}

#[test]
fn missing_anchor_is_rejected() {
    // Point the anchor symbol's name one byte further into the string table:
    // `M_CPU_QT53`.
    let l = layout();
    let name = u32_at(OBJ, l.anchor_sym) + 1;
    let file = patched(l.anchor_sym, &name.to_le_bytes());
    rejected_anchor(&file, Stage::Elf);
    // The function is still selectable by symbol, without an anchor fixup.
    assert_eq!(lift_symbol(&file).unwrap().fixups().len(), 4);
    // The renamed anchor is found under its new name.
    let ok = lift::checked(&file, Selector::Anchor("M_CPU_QT53")).unwrap();
    assert_eq!(ok.functions().len(), 1);
    // A name that never existed.
    let e = lift::checked(OBJ, Selector::Anchor("PM_CPU_QT54")).unwrap_err();
    assert_eq!(e.stage, Stage::Elf, "{e}");
    // The function symbol is not an anchor (an anchor is a data symbol).
    let e = lift::checked(OBJ, Selector::Anchor(FN_SYM)).unwrap_err();
    assert_eq!(e.stage, Stage::Elf, "{e}");
}

#[test]
fn duplicate_anchor_is_rejected() {
    // Rename `.LCPI0_1` to the anchor's name: two defined symbols named
    // `PM_CPU_QT53`.
    let l = layout();
    let name = u32_at(OBJ, l.anchor_sym);
    let file = patched(l.lcpi_sym, &name.to_le_bytes());
    rejected_anchor(&file, Stage::Elf);
    // Symbol selection is unaffected.
    lift_symbol(&file).unwrap();
}

#[test]
fn anchor_symbol_shape_is_checked() {
    let l = layout();
    // Size 8 -> 4 and STT_OBJECT -> STT_NOTYPE.
    rejected_anchor(&patched(l.anchor_sym + 16, &4u64.to_le_bytes()), Stage::Elf);
    let info = OBJ[l.anchor_sym + 4] & 0xf0;
    rejected_anchor(&patched(l.anchor_sym + 4, &[info]), Stage::Elf);
}

#[test]
fn bad_anchor_addend_is_rejected() {
    let l = layout();
    // S + A must be the function entry (addend 0): interior, before and far
    // past it all fail.
    for addend in [1i64, 16, 1036, -1, 4096, i64::MAX, i64::MIN] {
        let file = patched(l.rela_anchor + 16, &addend.to_le_bytes());
        rejected_anchor(&file, Stage::Elf);
        lift_symbol(&file).expect("the function itself is untouched");
    }
}

#[test]
fn partial_or_foreign_anchor_relocation_is_rejected() {
    let l = layout();
    // R_X86_64_32 writes only four of the anchor's eight bytes.
    let partial = patched(l.rela_anchor + 8, &oelf::R_X86_64_32.to_le_bytes());
    rejected_anchor(&partial, Stage::Elf);
    // R_X86_64_PC32 / GOTPCREL / PLT32 are not the anchor's absolute field.
    for ty in [
        oelf::R_X86_64_PC32,
        oelf::R_X86_64_GOTPCREL,
        oelf::R_X86_64_PLT32,
        oelf::R_X86_64_NONE,
    ] {
        rejected_anchor(&patched(l.rela_anchor + 8, &ty.to_le_bytes()), Stage::Elf);
    }
    // A field that starts inside the symbol and ends outside it.
    rejected_anchor(&patched(l.rela_anchor, &4u64.to_le_bytes()), Stage::Elf);
}

#[test]
fn partial_or_foreign_hole_relocations_are_rejected() {
    let l = layout();
    let first = l.rela_text;
    // The first PC32 field moved one byte: no longer the disp32 of its RIP
    // operand.
    for delta in [-1i64, 1, 2] {
        let off = (47 + delta) as u64;
        rejected_by_both(&patched(first, &off.to_le_bytes()), Stage::Elf);
    }
    // R_X86_64_NONE / PC16 / 32 / PLT32 / GOTPCREL in place of PC32.
    for ty in [
        oelf::R_X86_64_NONE,
        oelf::R_X86_64_PC16,
        oelf::R_X86_64_32,
        oelf::R_X86_64_PLT32,
        oelf::R_X86_64_GOTPCREL,
        oelf::R_X86_64_64,
    ] {
        rejected_by_both(&patched(first + 8, &ty.to_le_bytes()), Stage::Elf);
    }
    // A relocation on an instruction that has no RIP operand (pc 0 is `mov`).
    rejected_by_both(&patched(first, &1u64.to_le_bytes()), Stage::Elf);
    // The relocated field's whole 8-byte view would run past the extent.
    let off = ST_SIZE - 2;
    rejected_by_both(&patched(first, &off.to_le_bytes()), Stage::Elf);
}

#[test]
fn a_changed_hole_addend_is_never_taken_for_the_receipt() {
    // The RIP-relative target is S + A + (next_pc - P): changing A moves the
    // constant the instruction names. Either the lift rejects it, or the
    // fixups it reports differ from the receipt's.
    let good = golden();
    let file = patched(layout().rela_text + 16, &(-8i64).to_le_bytes());
    for sel in SELECTORS {
        match lift::checked(&file, sel) {
            Ok(l) => assert_ne!(l.fixups(), &good.fixups()[..l.fixups().len()]),
            Err(e) => assert_eq!(e.stage, Stage::Elf, "{e}"),
        }
    }
}

// ---------------------------------------------------------------------------
// Negative: a changed typed field.
// ---------------------------------------------------------------------------

fn reg(i: u8) -> Option<Operand> {
    Some(Operand::Reg(Reg::gpr(i, GprWidth::W64).unwrap()))
}

/// Re-encodes instruction `at` (by index) with `mutate` applied to its
/// arguments and returns the whole object with the new bytes spliced in; the
/// replacement has the original length.
fn with_changed_field(
    l: &Lifted,
    at: usize,
    mutate: impl FnOnce(&mut [Option<Operand>; 4]),
) -> Vec<u8> {
    let f = &l.functions()[0];
    let old = &f.insts()[at];
    let mut args = *old.inst().args();
    mutate(&mut args);
    let new = Inst::new(table::row(old.inst().id()), args, *old.inst().choices()).unwrap();
    let new_bytes = encode::one(&new).unwrap();
    let old_bytes = encode::one(old.inst()).unwrap();
    assert_eq!(new_bytes.len(), old_bytes.len(), "equal-length replacement");
    assert_ne!(new_bytes.as_bytes(), old_bytes.as_bytes());

    let image = elf::extract(OBJ, Selector::Anchor(ANCHOR)).unwrap();
    let mut stream: Vec<u8> = Vec::new();
    for (i, inst) in f.insts().iter().enumerate() {
        let enc = if i == at {
            new_bytes
        } else {
            encode::one(inst.inst()).unwrap()
        };
        stream.extend_from_slice(enc.as_bytes());
    }
    image.splice(&[&stream]).unwrap()
}

#[test]
fn a_changed_typed_field_fails_identity() {
    let r = receipt();
    let want = receipt_map(&receipt_insts(&r));
    let l = golden();
    let text = layout().text;
    let insts = l.functions()[0].insts();
    // pc 0 is `mov rax, rsi` and pc 3 is `shr rax, 7`.
    assert_eq!(insts[0].inst().id(), FormId::MovRm64R64);
    assert_eq!(insts[1].inst().id(), FormId::ShrRm64I8);
    let mutants = [
        // Destination register rax -> rcx.
        with_changed_field(&l, 0, |a| a[0] = reg(1)),
        // Shift count 7 -> 6.
        with_changed_field(&l, 1, |a| a[1] = Some(Operand::Imm(6))),
    ];
    for file in &mutants {
        assert_eq!(file.len(), OBJ.len());
        assert!(file != OBJ, "the mutant must differ from the golden");
        // A mutated object is still a perfectly good typed object ...
        let m = lift_anchor(file).expect("an equal-length edit still lifts");
        assert_eq!(m.functions()[0].insts().len(), INSTRUCTIONS);
        // ... but it no longer carries the receipt's bytes,
        assert_ne!(byte_map(&m, file, text), want);
        // and its fresh re-encodings splice to itself, not to the golden.
        assert!(reencoded_splice(&m, file) == *file);
        assert!(reencoded_splice(&m, file) != OBJ);
        // The golden's typed stream is not the mutant's.
        assert_ne!(m.functions()[0].sha256(), l.functions()[0].sha256());
        assert_ne!(m.sha256(), l.sha256());
    }
    // Exactly one instruction differs in each mutant, at the expected PC.
    for (file, pc) in mutants.iter().zip([0usize, 3]) {
        let diff: Vec<usize> = (0..OBJ.len()).filter(|&i| file[i] != OBJ[i]).collect();
        assert!(!diff.is_empty());
        assert!(
            diff.iter().all(|&i| i >= text + pc && i < text + pc + 4),
            "{diff:?}"
        );
    }
}

#[test]
fn a_flipped_byte_in_the_extent_never_goes_unnoticed() {
    // Flip every bit-0 of a sample of bytes: the lift either rejects the
    // object or reproduces it exactly (never a silently different one), and a
    // lift that succeeds never reports the receipt's byte map.
    let r = receipt();
    let want = receipt_map(&receipt_insts(&r));
    let text = layout().text;
    let mut rejected = 0;
    let mut lifted = 0;
    for pc in (0..ST_SIZE as usize).step_by(7) {
        let mut file = OBJ.to_vec();
        file[text + pc] ^= 1;
        match lift_anchor(&file) {
            Err(_) => rejected += 1,
            Ok(m) => {
                lifted += 1;
                assert_ne!(byte_map(&m, &file, text), want, "pc {pc}");
                assert!(reencoded_splice(&m, &file) == file, "pc {pc}");
            }
        }
    }
    assert!(rejected + lifted > 100);
}

// ---------------------------------------------------------------------------
// Synthetic objects: external, indirect, partial calls and the local-call
// closure (R6).
// ---------------------------------------------------------------------------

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

/// ELF with one `.text.sN` section per entry of `sections`, defined function
/// symbols, undefined function symbols `externs`, relocations by symbol name
/// and, optionally, an anchor `(name, target function)`: an 8-byte data
/// symbol in `.data.rel.ro.<name>` with an `R_X86_64_64` to the target at
/// addend 0.
fn build(
    sections: &[&[u8]],
    defs: &[Def<'_>],
    externs: &[&str],
    relocs: &[Rel<'_>],
    anchor: Option<(&str, &str)>,
) -> Vec<u8> {
    let mut o = WObject::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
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
    let mut syms = BTreeMap::new();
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

const RET: [u8; 1] = [0xc3];

fn call(rel: i32) -> Vec<u8> {
    [&[0xe8][..], &rel.to_le_bytes()].concat()
}

fn cat(parts: &[&[u8]]) -> Vec<u8> {
    parts.concat()
}

fn names(l: &Lifted) -> Vec<&str> {
    l.functions().iter().map(|f| f.symbol()).collect()
}

fn calls(l: &Lifted) -> Vec<(usize, u64, Option<u64>)> {
    l.edges()
        .iter()
        .filter(|e| e.kind() == EdgeKind::Call)
        .map(|e| (e.function(), e.from(), e.to()))
        .collect()
}

#[test]
fn external_calls_are_rejected() {
    let main = cat(&[&call(0), &RET]);
    // Undefined target through PLT32 and through PC32.
    for r_type in [oelf::R_X86_64_PLT32, oelf::R_X86_64_PC32] {
        let file = build(
            &[&main],
            &[def("f", 0, 0, 6, GLOBAL)],
            &["ext"],
            &[rel(0, 1, "ext", -4, r_type)],
            None,
        );
        let e = lift::checked(&file, Selector::Symbol("f")).unwrap_err();
        assert_eq!(e.stage, Stage::Elf, "{e}");
    }
    // A default-visibility global callee is interposable, hence external.
    let file = build(
        &[&main, &RET],
        &[def("f", 0, 0, 6, GLOBAL), def("g", 1, 0, 1, GLOBAL)],
        &[],
        &[plt32(0, 1, "g", -4)],
        None,
    );
    let e = lift::checked(&file, Selector::Symbol("f")).unwrap_err();
    assert_eq!(e.stage, Stage::Elf, "{e}");
    // A call with a zero displacement and no relocation names no function.
    let file = build(&[&main], &[def("f", 0, 0, 6, GLOBAL)], &[], &[], None);
    let e = lift::checked(&file, Selector::Symbol("f")).unwrap_err();
    assert!(matches!(e.stage, Stage::Elf | Stage::Cfg), "{e}");
    // A GOT-relative call is neither a constant nor a local call.
    let file = build(
        &[&main, &RET],
        &[def("f", 0, 0, 6, GLOBAL), def("g", 1, 0, 1, LOCAL)],
        &[],
        &[rel(0, 1, "g", -4, oelf::R_X86_64_GOTPCREL)],
        None,
    );
    let e = lift::checked(&file, Selector::Symbol("f")).unwrap_err();
    assert_eq!(e.stage, Stage::Elf, "{e}");
}

#[test]
fn a_partial_call_relocation_is_rejected() {
    let main = cat(&[&call(0), &RET]);
    let mk = |offset: u64, r_type: u32| {
        build(
            &[&main, &RET],
            &[def("f", 0, 0, 6, GLOBAL), def("g", 1, 0, 1, LOCAL)],
            &[],
            &[rel(0, offset, "g", -4, r_type)],
            None,
        )
    };
    // The rel32 field is bytes 1..5. A field one byte early or late covers the
    // opcode or runs into the next instruction; neither is the whole field.
    for offset in [0u64, 2, 3] {
        let e =
            lift::checked(&mk(offset, oelf::R_X86_64_PLT32), Selector::Symbol("f")).unwrap_err();
        assert_eq!(e.stage, Stage::Elf, "offset {offset}: {e}");
    }
    // A two-byte or 8-byte relocation is not a call field.
    for r_type in [oelf::R_X86_64_PC16, oelf::R_X86_64_64, oelf::R_X86_64_32] {
        let e = lift::checked(&mk(1, r_type), Selector::Symbol("f")).unwrap_err();
        assert_eq!(e.stage, Stage::Elf, "type {r_type}: {e}");
    }
    // The control: the whole field lifts.
    let ok = lift::checked(&mk(1, oelf::R_X86_64_PLT32), Selector::Symbol("f")).unwrap();
    assert_eq!(names(&ok).len(), 2);
}

#[test]
fn a_local_call_closure_has_two_functions_and_one_call_edge() {
    for (r_type, kind) in [
        (oelf::R_X86_64_PLT32, RelocKind::Plt32),
        (oelf::R_X86_64_PC32, RelocKind::Pc32),
    ] {
        let main = cat(&[&call(0), &RET]);
        for anchor in [None, Some(("ANCH", "main"))] {
            let file = build(
                &[&main, &RET],
                &[def("main", 0, 0, 6, HIDDEN), def("g", 1, 0, 1, LOCAL)],
                &[],
                &[rel(0, 1, "g", -4, r_type)],
                anchor,
            );
            let sel = match anchor {
                Some((a, _)) => Selector::Anchor(a),
                None => Selector::Symbol("main"),
            };
            let l = lift::checked(&file, sel).unwrap();
            assert_eq!(names(&l), ["main", "g"]);
            assert_eq!(calls(&l), [(0, 0, Some(0))], "one call edge to g's entry");
            assert_eq!(
                l.edges()
                    .iter()
                    .filter(|e| e.kind() == EdgeKind::Return)
                    .count(),
                2
            );
            assert_eq!(l.functions()[0].insts()[0].inst().id(), FormId::CallRel32);
            assert_eq!(l.functions()[0].insts()[0].fixup(), Some(0));
            // The call fixup, then (anchor lifts only) the anchor's.
            let fx = l.fixups();
            assert_eq!(fx.len(), 1 + usize::from(anchor.is_some()));
            assert_eq!(
                (fx[0].kind(), fx[0].addend(), fx[0].symbol()),
                (kind, -4, "g")
            );
            assert_eq!(fx[0].offset(), 1);
            assert_eq!(fx[0].target(), Some((l.functions()[1].section(), 0)));
            if anchor.is_some() {
                assert_eq!(fx[1].kind(), RelocKind::Abs64);
            }
            assert!(l.data().is_empty());
            // The whole object is the splice of the fresh re-encodings of both
            // functions.
            let streams: Vec<Vec<u8>> = l
                .functions()
                .iter()
                .map(|f| {
                    f.insts()
                        .iter()
                        .flat_map(|i| encode::one(i.inst()).unwrap().as_bytes().to_vec())
                        .collect()
                })
                .collect();
            let image = elf::extract_with(&file, sel, &[(l.functions()[1].section(), 0)]).unwrap();
            assert_eq!(image.holes().len(), 2);
            let reps: Vec<&[u8]> = streams.iter().map(Vec::as_slice).collect();
            assert!(image.splice(&reps).unwrap() == file);
        }
    }
}

#[test]
fn recursion_is_rejected() {
    let selfcall = cat(&[&call(0), &RET]);
    // Through a relocation to its own entry.
    let file = build(
        &[&selfcall],
        &[def("f", 0, 0, 6, HIDDEN)],
        &[],
        &[plt32(0, 1, "f", -4)],
        None,
    );
    let e = lift::checked(&file, Selector::Symbol("f")).unwrap_err();
    assert_eq!(e.stage, Stage::Cfg, "{e}");
    // Through its own displacement (call .+5-5).
    let code = cat(&[&call(-5), &RET]);
    let file = build(&[&code], &[def("f", 0, 0, 6, GLOBAL)], &[], &[], None);
    let e = lift::checked(&file, Selector::Symbol("f")).unwrap_err();
    assert_eq!(e.stage, Stage::Cfg, "{e}");
    // main -> a -> b -> a.
    let file = build(
        &[&selfcall, &selfcall, &selfcall],
        &[
            def("main", 0, 0, 6, GLOBAL),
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
    let e = lift::checked(&file, Selector::Symbol("main")).unwrap_err();
    assert_eq!(e.stage, Stage::Cfg, "{e}");
    // A diamond (main -> a, b; a, b -> c) is not recursion.
    let two = cat(&[&call(0), &call(0), &RET]);
    let one = cat(&[&call(0), &RET]);
    let file = build(
        &[&two, &one, &one, &RET],
        &[
            def("main", 0, 0, 11, GLOBAL),
            def("a", 1, 0, 6, LOCAL),
            def("b", 2, 0, 6, LOCAL),
            def("c", 3, 0, 1, LOCAL),
        ],
        &[],
        &[
            plt32(0, 1, "a", -4),
            plt32(0, 6, "b", -4),
            plt32(1, 1, "c", -4),
            plt32(2, 1, "c", -4),
        ],
        None,
    );
    let l = lift::checked(&file, Selector::Symbol("main")).unwrap();
    assert_eq!(l.functions().len(), 4);
    assert_eq!(calls(&l).len(), 4);
}

// ---------------------------------------------------------------------------
// The ignored drift check.
// ---------------------------------------------------------------------------

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("crates/peacemaker-x86 sits two levels below the repo root")
        .to_path_buf()
}

/// `ROCM_PATH` (default `/opt/rocm`), then `lib/llvm/bin`, else `llvm/bin`;
/// never a bare PATH lookup.
fn rocm_llvm_bin() -> PathBuf {
    let root = std::env::var_os("ROCM_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/opt/rocm"));
    let candidates = [root.join("lib/llvm/bin"), root.join("llvm/bin")];
    candidates
        .iter()
        .find(|p| p.is_dir())
        .cloned()
        .unwrap_or_else(|| {
            panic!(
                "no ROCm LLVM bin directory (tried {}); the drift check never skips",
                candidates
                    .iter()
                    .map(|p| p.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })
}

/// Runs `cmd` and returns its stdout; a spawn failure or a non-zero exit
/// panics with both streams.
fn run(cmd: &mut Command) -> String {
    let out = cmd
        .output()
        .unwrap_or_else(|e| panic!("cannot run {cmd:?}: {e}"));
    assert!(
        out.status.success(),
        "{cmd:?} failed ({}):\n{}\n{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).expect("utf-8 output")
}

fn lines_of(s: &str) -> Vec<String> {
    let mut v: Vec<String> = s.lines().map(str::to_string).collect();
    while v.last().is_some_and(|l| l.trim().is_empty()) {
        v.pop();
    }
    v
}

fn receipt_lines(v: &Value) -> Vec<String> {
    let mut out: Vec<String> = v
        .as_array()
        .expect("array of lines")
        .iter()
        .map(|l| l.as_str().unwrap().to_string())
        .collect();
    while out.last().is_some_and(|l| l.trim().is_empty()) {
        out.pop();
    }
    out
}

/// `(pc, bytes, whitespace-normalized text)` of every instruction line of an
/// `llvm-objdump -d` listing of one section.
fn objdump_instructions(listing: &str) -> Vec<(u64, Vec<u8>, String)> {
    listing
        .lines()
        .filter(|l| l.starts_with(' '))
        .filter_map(|l| {
            let (addr, rest) = l.split_once(':')?;
            let pc = u64::from_str_radix(addr.trim(), 16).ok()?;
            let mut cols = rest.split('\t');
            let bytes = cols.next()?;
            let text = cols.collect::<Vec<_>>().join(" ");
            let bytes: Vec<u8> = bytes
                .split_whitespace()
                .map(|b| u8::from_str_radix(b, 16).expect("hex byte"))
                .collect();
            Some((
                pc,
                bytes,
                text.split_whitespace().collect::<Vec<_>>().join(" "),
            ))
        })
        .collect()
}

/// M0 drift check (design lines 169–183): rebuilds `qt53.o` from the frozen
/// inputs with the receipt's rustc command and compares. Fails (never skips)
/// when rustc or an LLVM tool is missing; never rewrites the golden.
#[test]
#[ignore = "runs rustc and the ROCm LLVM tools; run with `-- --ignored`"]
fn qt53_object_regenerates_identically() {
    let r = receipt();
    let root = repo_root();

    // 1. The pinned compiler.
    let vv = run(Command::new("rustc").arg("-vV").current_dir(&root));
    assert_eq!(
        lines_of(&vv),
        receipt_lines(&r["rustc_vV"]),
        "`rustc -vV` differs from the M0 receipt: explicit review, never an in-place update"
    );

    // 2. The frozen inputs.
    let inputs = r["inputs_sha256"].as_object().expect("inputs_sha256");
    assert_eq!(inputs.len(), 4);
    for (path, want) in inputs {
        let bytes = fs::read(root.join(path)).unwrap_or_else(|e| panic!("read {path}: {e}"));
        assert_eq!(
            hex(&sha256(&bytes)),
            want.as_str().unwrap(),
            "input {path} drifted from the M0 receipt"
        );
    }

    // 3. The ROCm tools, resolved from ROCM_PATH, never from PATH.
    let bin = rocm_llvm_bin();
    let tool = |name: &str| {
        let p = bin.join(name);
        assert!(p.is_file(), "{} is missing", p.display());
        p
    };
    for name in ["llvm-mc", "llvm-readobj", "llvm-objdump"] {
        let p = tool(name);
        let want = &r["tools"][name];
        let bytes = fs::read(&p).unwrap();
        assert_eq!(
            hex(&sha256(&bytes)),
            want["sha256"].as_str().unwrap(),
            "{} drifted from the M0 receipt",
            p.display()
        );
        let v = run(Command::new(&p).arg("--version"));
        assert_eq!(
            lines_of(&v),
            receipt_lines(&want["version"]),
            "{name} --version"
        );
    }

    // 4. A fresh output directory under the target tmpdir.
    let parent = Path::new(env!("CARGO_TARGET_TMPDIR"));
    fs::create_dir_all(parent).unwrap();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = parent.join(format!(
        "pm-x86-corpus-drift-{}-{nanos}",
        std::process::id()
    ));
    fs::create_dir(&dir).expect("fresh output directory");

    // 5. The receipt's own command line, with $D = the fresh directory.
    let command = r["rustc_command"].as_str().unwrap();
    assert!(command.starts_with("rustc "), "{command}");
    let dir_str = dir.to_str().expect("utf-8 temp path");
    let args: Vec<String> = command
        .split_whitespace()
        .skip(1)
        .map(|a| a.replace("$D", dir_str))
        .collect();
    assert!(args.iter().any(|a| a == "--target"), "{command}");
    let mut rustc = Command::new("rustc");
    rustc.args(&args).current_dir(&root);
    run(&mut rustc);
    let produced = fs::read(dir.join("qt53.o")).expect("rustc produced qt53.o");

    // 6. Byte identity with the committed golden.
    if produced != OBJ {
        let at = produced
            .iter()
            .zip(OBJ)
            .position(|(a, b)| a != b)
            .unwrap_or(produced.len().min(OBJ.len()));
        panic!(
            "qt53.o drifted: regenerated {} bytes sha256 {}, committed {} bytes sha256 {}, \
             first difference at byte {at}; the golden is never rewritten here \
             (kept in {})",
            produced.len(),
            hex(&sha256(&produced)),
            OBJ.len(),
            hex(&sha256(OBJ)),
            dir.display()
        );
    }
    assert_eq!(
        hex(&sha256(&produced)),
        r["object_sha256"].as_str().unwrap()
    );

    // 7. The inspection commands of the receipt run on the regenerated object
    //    and agree with it: same instruction map as `.instructions[]`.
    let obj_path = dir.join("qt53.o");
    let readobj = run(Command::new(tool("llvm-readobj"))
        .args(["--file-headers", "--sections", "--symbols", "--relocations"])
        .arg(&obj_path));
    assert!(readobj.contains(FN_SYM) && readobj.contains(ANCHOR));
    let listing = run(Command::new(tool("llvm-objdump"))
        .args(["-dr", "--demangle", "--x86-asm-syntax=intel"])
        .arg(&obj_path));
    let got = objdump_instructions(&listing);
    let want: Vec<_> = receipt_insts(&r)
        .into_iter()
        .map(|i| {
            (
                i.pc,
                i.bytes,
                i.text.split_whitespace().collect::<Vec<_>>().join(" "),
            )
        })
        .collect();
    assert_eq!(got.len(), want.len());
    assert!(got == want, "llvm-objdump disagrees with the receipt");

    // 8. The regenerated object lifts to the receipt's instruction map.
    let l = lift_anchor(&produced).expect("the regenerated object lifts");
    assert_eq!(
        byte_map(&l, &produced, layout().text),
        receipt_map(&receipt_insts(&r))
    );

    fs::remove_dir_all(&dir).expect("remove the scratch directory");
}
